# Mô tả Thuật toán (Mã giả), Testbed Độc lập và Giới hạn Trung thực

*(Sinh tự động từ `build_t12_results_bundle.py` cho bộ kết quả T12.)*

---

## Thuật toán 1: Ngưỡng thích nghi trực tuyến không nhãn (`AT` — `TargetReference`)

```text
Input:
  - Luồng cửa sổ W_1, W_2, ..., W_T (tối đa max_packets = 1000 gói hoặc max_buffer_seconds = 30s)
  - Mô hình GAN-VAE đóng băng f_enc(x) -> mu, f_dec(mu) -> x_hat, điểm lỗi tái tạo rec
  - Bộ kiểm tra phiên giao thức Inspector (không dùng nhãn)
  - Tham số mặc định:
      quantile = 0.996667, refresh_windows = 32,
      blocks = 6 (3 fit / 2 cal / 1 val), max_expansion = 1.25,
      min_contraction = 0.98, anchor_floor = 0.95,
      validation_tail = 0.10, min_actors = 3, max_actor_share = 0.40,
      source_alarm_mass = 0.50

State:
  - Với mỗi khóa vai trò giao thức k = (mqtt_version, role, flags, is_payload):
      blocks[k]       <- hàng đợi vòng tối đa 6 khối rời rạc
      active[k]       <- tham chiếu đang hoạt động (center, precision, knn, cuts)
      anchor_state[k] <- tham chiếu thế hệ đầu tiên (đóng băng chống đầu độc)
      anchor_cuts[k]  <- cuts của anchor_state[k]

Procedure AT_Step(W_t):
  1. Thu thập ứng viên đủ bằng chứng giao thức (CONNACK accepted / midstream sạch,
     không lỗi giao thức, không wildcard flood, rate <= 20 msg/s) -> members[k].
  2. Giai đoạn suy luận nhân quả (TRƯỚC khi cập nhật bộ nhớ):
     Với mỗi khóa k có active[k] != NULL:
       channels(s, x, mu, rec) = [rec, log1p(Mahalanobis(mu; s)), log1p(1-NN(x[:56]; s))]
       local_act = max_c ( channels(active[k])_c / active[k].cuts_c )
       Nếu anchor_state[k] != NULL và anchor_state[k] != active[k]:
         local_anc = max_c ( channels(anchor_state[k])_c / anchor_state[k].cuts_c )
         score_t[k] = min(local_act, local_anc)   // Chống co rút & bảo vệ miền gốc
       Ngược lại:
         score_t[k] = local_act
       Đánh dấu gói thuộc k: attack = (score_t[k] > 1.0)
  3. Giai đoạn thu thập mẫu giả-lành (pseudo-benign) SAU khi đã chốt quyết định W_t:
     Nếu OOD(members[k]) (tỷ lệ nguồn báo động >= source_alarm_mass):
       Lọc eligible = members[k] nếu active[k]==NULL else {j in members[k] : score_t[j] <= collect_gate}
       Áp giới hạn đa dạng: per_session <= 8, per_actor <= 32, rows_per_block <= 128
       Nếu |taken| >= 16: thêm khối (x, mu, rec, session, actor, t) vào blocks[k]
  4. Khi |blocks[k]| == 6 và (t - last_fit[k]) >= refresh_windows:
       Cân bằng theo actor (cap <= max_actor_share = 0.40)
       Tách rời rạc: Train = blocks[0:3], Cal = blocks[3:5], Val = blocks[5:6]
       Fit LedoitWolf(mu_train) (eigenvalue floor) + KD-Tree 1-NN(x_train[:56])
       cuts_raw = quantile(channels(Cal), q = 0.9967, method='higher')
       cuts_new = max(cuts_raw * [1.10, 1.15, 1.0], [1e-5, 0.50, 0.25])
       Kiểm tra đuôi Val: outside = mean(max_c(channels(Val)_c / cuts_new_c) > 1.0)
       Nếu outside > validation_tail (0.10): TỪ CHỐI ('later_window_tail_rejected')
       Ngược lại:
         Nếu anchor_state[k] == NULL:
           anchor_state[k] = state_new; anchor_cuts[k] = cuts_new.copy()
         Ngược lại (kẹp chống bánh cóc / anti-ratchet):
           cuts_new = min(cuts_new, old_cuts * max_expansion)
           floor    = max(old_cuts * min_contraction, anchor_cuts[k] * anchor_floor)
           cuts_new = max(cuts_new, floor)
         Triển khai active[k] = state_new cho CỬA SỔ TIẾP THEO (t + 1).
```

---

## Thuật toán 1b: Mở rộng `V8.5.3` (`--at-v2`, cửa sổ đồng nhất `512/10s`, đóng băng tại commit `aafa9e7`)

```text
Mục tiêu: khắc phục tắc nghẽn khởi động lạnh trên mạng tốc độ thấp / 1-gateway (Exp 1.1b/1.2b)
mà không làm yếu cơ chế chống đầu độc:
  1. Sửa khóa retry 32 cửa sổ trên lần fit khởi động lạnh thất bại (retry ngay khi có khối mới).
  2. Bootstrap 3 khối rời rạc (1 fit / 1 cal / 1 val) khi all_clean (hard_ratio <= 0.02):
       min_fit = min_cal = min_val = 8; tự động nâng cấp lên 6 khối đầy đủ (48 / 32 / 16).
  3. Fallback 1-gateway/NAT có khóa thuần khiết:
       CHỈ cho phép khi all_clean (hard_ratio <= 0.02 trên mọi khối),
       >= 4 phiên MQTT sạch khác nhau, mỗi phiên <= 40% số mẫu, và validation_tail <= 0.10.
  4. Dùng cửa sổ đồng nhất (512 gói / 10.0s — KHÔNG đổi độ dài cửa sổ giữa chừng để tránh lệch
     phân phối window_features). Đã kiểm chứng mù trên Exp 1.1b (FPR 7.101%) & Exp 1.2b (FPR 6.648% Q8_0 / 4.692% FP32).
```

---

## Thuật toán 2: Thoát sớm không nhãn tấn công (`T3`: Split-Conformal + Learn-then-Test 3-Exit)

```text
Calibration (Offline, 0 nhãn tấn công — self-supervised consistency + nominal-benign captures):
  1. Chạy GAN-VAE đầy đủ (Exit 3) trên tập hiệu chuẩn benign rời rạc D_cal
     để thu bộ điểm tin cậy Exit 1 (s_1) và Exit 2 (s_2) cùng nhãn bất nhất so với Exit 3.
  2. Chọn mức FPR mục tiêu alpha = 0.01, giới hạn rủi ro bất nhất epsilon = 0.01,
     độ tin cậy 1 - delta = 0.95 (bonferroni / Learn-then-Test fixed-sequence test).
  3. Tính ngưỡng conformal hai phía cho Exit 1 và Exit 2 -> lưu vào `eefp_conformal.pkl`.
  4. Tính số gói dành riêng ngẫu nhiên (Serfling-Hoeffding finite-population bound, eta = 0.10)
     để luôn chuyển tới Exit 3 cập nhật AT không thiên lệch: `reserved = 157 / 137 / 108` gói.

Inference (Online trên từng cửa sổ W_t, N gói):
  1. Chọn ngẫu nhiên không hoàn lại R gói (`reserved`) chuyển thẳng tới Exit 3.
  2. Tại Exit 1 (0 lượt gọi VAE Decoder):
     Với các gói không nằm trong `reserved` và không vi phạm giao thức/session risk:
       Tính conformal p-value từ bộ phân loại Exit 1 (`eefp_exit1_conformal.onnx`).
       Nếu p_normal >= alpha và p_attack < alpha  -> Thoát sớm: Benign (Exit 1).
       Ngược lại nếu p_attack >= alpha và p_normal < alpha -> Thoát sớm: Attack (Exit 1).
       Ngược lại (vùng bất định - Uncertainty Band) -> Chuyển tiếp sang Exit 2.
  3. Tại Exit 2 (VAE Encoder + AT active/anchor refs, chưa chạy full Decoder):
     Tính conformal p-value từ bộ phân loại Exit 2 (`eefp_exit2_conformal.onnx`).
     Nếu nằm ngoài vùng bất định (và online_ref_ok nếu dùng AT) -> Thoát sớm (Exit 2).
     Ngược lại -> Chuyển tiếp sang Exit 3.
  4. Tại Exit 3 (Full VAE Decoder + DiversityExit + TargetReference AT):
     Chốt dự đoán đầy đủ cho toàn bộ gói bất định + gói `reserved`.
  5. Gắn cờ telemetry `warming_up=True` cho các cửa sổ đầu trước khi AT triển khai thế hệ 1.
```

---

## Mô tả Testbed Kiểm định Mù Độc lập (`t4_blind_8h`)

- **Thiết bị:** Raspberry Pi 4 Model B (4 GB RAM, `aarch64`, `venv_int8`, ONNX Runtime `ort_threads=1`).
- **Tập khóa trước (`LOCK.json`):** Tổng `1,237,447` gói, `15,571` luồng, `locked_before_first_model_run = True`, `0` chỉnh sửa mã/ngưỡng sau khi khóa.
- **Thành phần:** 16 cảm biến giả lập (`paho-mqtt`, MQTT QoS 0/1/2) thu nền benign 7.67 giờ (8 file PCAP theo giờ, 519,698 gói) + 1 phiên tấn công trực tiếp gồm 8 kịch bản (`connect_flood`, `mqtt_bruteforce`, `mqtt_malformed_fuzz`, `publish_flood`, `slowite_dos`, `subscribe_wildcard`, `tcp_syn_flood`, `udp_flood_portscan`), `0` gói rơi ở kernel.
- **Khuyến nghị cấu hình cửa sổ từ T9 (đã kiểm chứng trên Pi 4):** Trên testbed đa cảm biến `t3_blind` (`1,069,467` gói), **`512 / 10s`** vượt trội (dominate) hoàn toàn `1000 / 30s`: `F1=99.589%` (`+0.130` đpt), `FPR=6.435%` (`-2.392` đpt), giảm **`~2×` độ trễ** (`p50=62.5ms`, `p95=676.9ms`, `p99=2263.8ms`). Giữ `1000 / 30s` khi cần tái lập SHA-256 lịch sử; tránh `256 / 5s` vì FPR tăng vọt lên `62.10%`.

---

## Các Hạn chế & Ghi nhận Trung thực (Limitations)

1. **Lượng tử hóa `Q8_0` là nén trọng số `W8A32`, không phải thực thi số nguyên `W8A8`:** Khi suy luận, ONNX Runtime vẫn giải lượng tử hóa về `FP32` để nhân ma trận. Lý do: phép chia `rec / divisors[0]` (`0.001545`) và ma trận chính xác Mahalanobis (`lambda_max ≈ 100,000.04`) rất nhạy với sai số kích hoạt 8-bit.
2. **Đo công suất (`J/pkt`) và phần cứng yếu hơn (`Pi Zero 2W`, `Pi 3`):** Ghi rõ **`NOT_MEASURED`** do chưa có đồng hồ đo công suất USB/INA219 và thiết bị phần cứng tương ứng.
3. **Hiệu năng trên Raspberry Pi 4 sau T7:** Tối ưu thuần Python T7 đạt **`1.56×`** trên PC (`489.67s → 314.01s`, 4/4 SHA-256), và trên **Raspberry Pi 4** đạt **`1243.5 pkt/s`** (`1.72×` mốc `723.8 pkt/s`, `1.30×` bản trước T7), thông lượng không mất gói **`1372.6 pkt/s`** (`2.10×`), **khớp tuyệt đối SHA-256** (`True`).
4. **Hiệu ứng khởi động lạnh (`W1–W5`):** Khi chuyển sang mạng hoàn toàn mới, các cửa sổ đầu tiên chưa đủ 6 khối để AT triển khai thế hệ 1 nên FPR tạm thời cao hơn (ví dụ `t4_blind_8h` giờ 1: `7.66%` vs giờ 2–8: `3.26%–3.63%`); cần gắn cờ `warming_up` trong vận hành thực tế.
5. **Giới hạn của 4 bộ dữ liệu công khai (`edge`, `mqttset`, `mqtt_ids2020_260k`, `gothx_v1`):** Đây là các tập phát triển/đối chứng (một số dùng nhãn capture-proxy), không được tuyên bố là "kiểm định mù độc lập". Đánh giá mù độc lập thuộc riêng về `t4_blind_8h` (và `t3_blind`).
