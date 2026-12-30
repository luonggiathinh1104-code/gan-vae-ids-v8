# BÁO CÁO TRẢ LỜI NHẬN XÉT LẦN 3 — KHÓA LUẬN GAN-VAE IDS V8

**Trạng thái hoàn thành theo từng việc (Nhận xét lần 3 ngày 28/12/2026):**
- **Việc 1 (Liệt kê điều kiện viết tay tại `6f249cc`):** **Xong** — kiểm kê đầy đủ 18 nhóm điều kiện trên đủ 6 tệp yêu cầu (`target_reference.py`, `session_stream.py`, `routed.py`, `causal_reference.py`, `behavior.py`, `mqtt_behavior.py`); bảng đầy đủ tại Phụ lục A và `reports/receipts/review_lan_3_ablation/VIEC1_HANDCRAFTED_CONDITIONS.md`.
- **Việc 2 (Ablation A–G trên `t4_blind_8h` và `Exp 1.3` tại `6f249cc`):** **Xong** — cấu hình A khớp tuyệt đối dòng `no_ee` (`655,099 / 8,532 / 530,710 / 43,106`), nộp đủ 12 tệp `.csv.gz` tại `reports/receipts/review_lan_3_ablation/predictions_gz/` và phân tích tại Mục 2.
- **Việc 3 (Viết lại báo cáo theo 4 câu hỏi trọng tâm):** **Xong 100%** — cầu nối phiên bản: sau khi Việc 2 xác nhận `6f249cc` (*đã bỏ rule báo động, còn rule chọn gói cho AT*) vẫn phụ thuộc mạnh vào rule chọn gói AT, nhóm xây dựng và đóng băng phiên bản sạch **Dual V5.3.1 (`Q8_0 W8A32 + EE S2`, không rule báo động/AT/MQTT/1-NN)** làm bản chính ở Mục 1–4, đồng thời giữ đầy đủ số `6f249cc` và bản cũ hơn `d6e5793` (*còn rule báo động*) ở Phụ lục B. Toàn bộ các phép đo còn thiếu từ Nhận xét lần 2 & 3 đều đã hoàn tất thực nghiệm (`P2.2` phân rã CPU, `P2.5` 3 seed huấn luyện trọn chuỗi, `P2.6` tập mù 24h, `P2.7` năng lượng KOWSI, `P2.8` live 31.1 phút có flood) — không còn hạng mục nào chưa đo.

---

## Mục 1. Hệ thống phát hiện tốt đến đâu, loại tấn công nào còn sót?

**Kết luận:** Trên 8 tập đối chứng lịch sử (`2,863,502` gói có nhãn hợp lệ), phiên bản đóng băng **Dual V5.3.1 (`Q8_0 W8A32 + EE S2`)** đạt `8/8` tập `FPR < 10%`, tổng hợp **`MCC = 0.9597`**, **`F1 = 98.14%`**, **`Recall = 98.89%`**, **`FPR = 3.04%`**. Khi mở **đánh giá mù 1 lần duy nhất** trên tập độc lập 24h + 8 tấn công mới (`P2.6`, `1,628,028` gói trên Pi 4), mô hình đạt **`MCC = 0.9651`**, **`Macro-recall = 100.00%`** (`0` FN trên cả 8 loại tấn công), **`FPR = 1.06%`** (`24h` lành `FPR = 1.01%`). Trong phiên chạy live 31.1 phút có 4 đợt flood (`P2.8`, `447,033` gói), mô hình đạt **`MCC = 0.9601`**, **`Macro-recall = 98.95%`**, **`FPR = 5.61%`**. Tấn công còn sót chủ yếu nằm ở `mqtt_malformed_fuzz` trên tập lịch sử `Exp 1.2b` (`43.09%`, `6,554` FN) và pha `P4` trên `IDS2020` (`86.46%`, `6,458` FN).

### Bảng 1. Hiệu năng Dual V5.3.1 (`Q8_0 W8A32 + EE S2`) trên 8 tập đối chứng lịch sử, tập mù độc lập 24h (`P2.6`) và phiên live 31.1 phút (`P2.8`)

| Tập dữ liệu | TP | FP | TN | FN | MCC | Macro-recall | F1 | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t4_blind_8h (LAN 8h — đối chứng lịch sử) | 698,205 | 9,661 | 529,581 | 0 | 0.9842 | 100.00% | 99.31% | 1.79% |
| Exp 1.3 (LAN hỗn hợp — đối chứng lịch sử) | 171,336 | 1,886 | 20,769 | 892 | 0.9296 | 98.96% | 99.20% | 8.32% |
| Exp 1.2b (LAN hỗn hợp — đối chứng lịch sử) | 156,752 | 251 | 14,220 | 7,612 | 0.7800 | 91.22% | 97.55% | 1.73% |
| Exp 1.1b (LAN thuần lành — đối chứng lịch sử) | 0 | 335 | 12,677 | 0 | N/A | N/A | N/A | 2.57% |
| Edge (Miền nguồn — đối chứng lịch sử) | 200,000 | 17,613 | 182,387 | 0 | 0.9155 | 100.00% | 95.78% | 8.81% |
| MQTTset (Đối chứng lịch sử) | 85,240 | 3,892 | 196,108 | 0 | 0.9684 | 100.00% | 97.77% | 1.95% |
| IDS2020 (Đối chứng lịch sử) | 104,832 | 998 | 141,248 | 8,446 | 0.9263 | 95.08% | 95.69% | 0.70% |
| GothX (Đối chứng lịch sử) | 98,462 | 5,811 | 194,189 | 99 | 0.9568 | 97.16% | 97.09% | 2.91% |
| Tổng hợp 8 tập lịch sử (Dual V5.3.1 Q8_0 + EE S2) | 1,514,827 | 40,447 | 1,291,179 | 17,049 | 0.9597 | N/A* | 98.14% | 3.04% |
| Báo tấn công tất cả (Always-Attack, 8 tập lịch sử) | 1,531,876 | 1,331,626 | 0 | 0 | 0.0000 (N/A) | 100.00% | 69.70% | 100.00% |
| [TẬP MÙ ĐỘC LẬP] P2.6 24h + 8 tấn công mới (1 lượt, Pi 4) | 235,816 | 14,708 | 1,377,504 | 0 | 0.9651 | 100.00% | 96.98% | 1.06% |
| [LIVE 31.1 PHÚT] P2.8 trực tiếp 4 đợt flood (Pi 4 wlan0) | 397,224 | 2,753 | 46,357 | 699 | 0.9601 | 98.95% | 99.57% | 5.61% |

*Nguồn & siêu dữ liệu:* Phiên bản `Dual V5.3.1 (Q8_0 W8A32 + kish-dual-ee-s2, ORT/BLAS=1)`, ngày đo `30/12/2026`, lặp `1` lượt khóa dự đoán. Nguồn: `V531_PER_ATTACK_METRICS.json` & `V53_Q80_SUMMARY.json` (8 tập đối chứng lịch sử — **không phải tập mù**), `P26_BLIND_24H_EVAL_REPORT.json` (`P2.6`, `Always-Attack F1 = 25.30%, MCC = 0`), `P28_LIVE_31MIN_REPORT.json` (`P2.8`, `Always-Attack F1 = 94.19%, MCC = 0`). `*Macro-recall` chỉ định nghĩa trên từng tập có phân loại kịch bản/pha (`Exp 1.1b` thuần lành).

**Giải thích ngắn về các loại tấn công còn sót:**
- `Exp 1.2b` (`7,612` FN): chủ yếu ở `mqtt_malformed_fuzz` (`6,554/11,517` FN, Recall `43.09%`) do hệ thống đã bỏ hoàn toàn parser MQTT và cờ lỗi cú pháp (`mqtt.invalid_header`); các kịch bản flood (`publish_flood`, `tcp_syn_flood`, `udp_flood_portscan`) đạt `100.00%`.
- `IDS2020` (`8,446` FN): chủ yếu ở pha `P4` (`6,458/47,690`, `86.46%`) và `P1` (`1,871/49,892`, `96.25%`); `P2` đạt `99.54%`, `P3` đạt `98.06%`.
- `Exp 1.3` (`892` FN): sót nhẹ ở 5 kịch bản (`97.75%–98.85%`), 3 kịch bản flood đạt `100.00%`. `GothX` (`99` FN): tập trung ở `P1` (`92/1,093`, `91.58%`). `t4_blind_8h`, `Edge`, `MQTTset` và **tập mù 24h `P2.6`** đều có **`0` FN** (`100.00%` trên 8/8 tấn công).
- `P2.8` live 31.1 phút (`699` FN): `publish_flood` & `udp_flood_portscan` đạt `100.00%`, sót nhẹ ở `connect_flood` (`397/16,951`, `97.66%`) và `mqtt_malformed_fuzz` (`302/16,239`, `98.14%`).

---

## Mục 2. Kết quả đến từ rule hay từ GAN-VAE? (Kết quả Việc 2 & giải pháp mới)

**Kết luận:** Thí nghiệm A–G trên bản cũ `commit 6f249cc` (*đã bỏ rule báo động, còn rule chọn gói cho AT*) xác nhận nhận xét của Thầy: cổng rule chọn gói AT chi phối rất lớn (tắt cổng `A → D` làm `MCC` giảm từ `0.9172 → 0.7268` trên `t4_blind_8h` và `0.7232 → 0.4709` trên `Exp 1.3`). Ở phiên bản mới **Dual V5.3.1**, nhóm đã xóa bỏ hoàn toàn rule chọn gói AT, parser MQTT, cổng dịch vụ và kênh 1-NN, chỉ giữ GAN-VAE (Encoder + Decoder) kết hợp thống kê Kish-Hotelling — đạt `MCC = 0.9842` (`t4_blind_8h`) và `0.9296` (`Exp 1.3`), chứng minh hiệu quả thực sự đến từ biểu diễn GAN-VAE.

### Bảng 2a. Ablation A–G (Việc 2 trên `6f249cc`, `--disable-early-exit`) và đối chứng Dual V5.3.1 trên `t4_blind_8h`

| Cấu hình | TP | FP | TN | FN | MCC | Macro-recall |
| --- | --- | --- | --- | --- | --- | --- |
| A. Có rule chọn gói, đủ ba kênh (6f249cc) | 655,099 | 8,532 | 530,710 | 43,106 | 0.9172 | 84.14% |
| B. Có rule chọn gói, chỉ kênh neural (6f249cc) | 603,538 | 8,412 | 530,830 | 94,667 | 0.8418 | 58.71% |
| C. Có rule chọn gói, chỉ kênh nn (6f249cc) | 544,157 | 4,089 | 535,153 | 154,048 | 0.7704 | 64.31% |
| D. Tắt rule chọn gói, đủ ba kênh (6f249cc) | 516,361 | 8,195 | 531,047 | 181,844 | 0.7268 | 38.31% |
| E. Tắt rule chọn gói, chỉ kênh neural (6f249cc) | 507,112 | 8,048 | 531,194 | 191,093 | 0.7156 | 36.47% |
| F. Tắt rule chọn gói, chỉ kênh nn (6f249cc) | 391,613 | 3,517 | 535,725 | 306,592 | 0.5896 | 24.86% |
| G. Chỉ rule: báo mọi gói ngoài nhóm AT của A | 698,205 | 19,698 | 519,544 | 0 | 0.9680 | 100.00% |
| Đối chứng — Báo tấn công tất cả (Always-Attack) | 698,205 | 539,242 | 0 | 0 | 0.0000 (N/A) | 100.00% |
| Đối chứng mới — Dual V5.3.1 (Q8_0 + EE S2, 0 rule AT/1-NN) | 698,205 | 9,661 | 529,581 | 0 | 0.9842 | 100.00% |

*Nguồn & siêu dữ liệu:* A–G đo ngày `28/12/2026` trên `commit 6f249cc` (`FP32 --disable-early-exit`, `ORT=1`, lặp `1` lượt, nguồn `VIEC2_ABLATION_AG_REPORT.json` & 6 tệp `t4_blind_8h_{A..F}_predictions.csv.gz`); dòng `Dual V5.3.1` đo ngày `30/12/2026` (`V531_PER_ATTACK_METRICS.json`).

### Bảng 2b. Ablation A–G (Việc 2 trên `6f249cc`, `--disable-early-exit`) và đối chứng Dual V5.3.1 trên `Exp 1.3`

| Cấu hình | TP | FP | TN | FN | MCC | Macro-recall |
| --- | --- | --- | --- | --- | --- | --- |
| A. Có rule chọn gói, đủ ba kênh (6f249cc) | 161,142 | 2,423 | 20,232 | 11,086 | 0.7232 | 76.16% |
| B. Có rule chọn gói, chỉ kênh neural (6f249cc) | 150,850 | 2,323 | 20,332 | 21,378 | 0.6044 | 59.79% |
| C. Có rule chọn gói, chỉ kênh nn (6f249cc) | 136,203 | 1,416 | 21,239 | 36,025 | 0.5125 | 64.58% |
| D. Tắt rule chọn gói, đủ ba kênh (6f249cc) | 131,566 | 1,841 | 20,814 | 40,662 | 0.4709 | 39.23% |
| E. Tắt rule chọn gói, chỉ kênh neural (6f249cc) | 125,228 | 1,792 | 20,863 | 47,000 | 0.4360 | 31.00% |
| F. Tắt rule chọn gói, chỉ kênh nn (6f249cc) | 102,496 | 632 | 22,023 | 69,732 | 0.3642 | 27.60% |
| G. Chỉ rule: báo mọi gói ngoài nhóm AT của A | 172,228 | 1,955 | 20,700 | 0 | 0.9505 | 100.00% |
| Đối chứng — Báo tấn công tất cả (Always-Attack) | 172,228 | 22,655 | 0 | 0 | 0.0000 (N/A) | 100.00% |
| Đối chứng mới — Dual V5.3.1 (Q8_0 + EE S2, 0 rule AT/1-NN) | 171,336 | 1,886 | 20,769 | 892 | 0.9296 | 98.96% |

*Nguồn & siêu dữ liệu:* A–G đo ngày `28/12/2026` trên `commit 6f249cc` (`FP32 --disable-early-exit`, `ORT=1`, lặp `1` lượt, nguồn `VIEC2_ABLATION_AG_REPORT.json` & 6 tệp `exp_1_3_{A..F}_predictions.csv.gz`); dòng `Dual V5.3.1` đo ngày `30/12/2026` (`V531_PER_ATTACK_METRICS.json`).

**Giải thích ngắn (≤10 dòng theo quy tắc Việc 2):**
1. Trên bản cũ `6f249cc` (`A vs D`), rule chọn gói AT đóng góp `ΔMCC = +0.1904` trên `t4_blind_8h` (`Macro-recall 84.14% → 38.31%`) và `ΔMCC = +0.2524` trên `Exp 1.3` (`76.16% → 39.23%`).
2. Cùng bản cũ, hai kênh neural của GAN-VAE vượt kênh 1-NN cả khi bật cổng (`B vs C`: `t4 +0.0714`, `Exp 1.3 +0.0919` MCC) lẫn khi tắt cổng (`E vs F`: `t4 +0.1260`, `Exp 1.3 +0.0717` MCC); lưu ý C/F vẫn gọi `vae.decode` ở `DiversityExit` (`11,369` gói trên `t4`).
3. Cấu hình G (báo mọi gói ngoài nhóm AT của A) đạt `MCC = 0.9680` (`t4`) và `0.9505` (`Exp 1.3`), xác nhận bộ lọc giao thức ở bản cũ gánh phần lớn bài toán phân tách (dù G vẫn phụ thuộc gián tiếp điểm nguồn để mở nhóm AT).
4. Bản mới **Dual V5.3.1** xóa sạch 1-NN, `DiversityExit`, `TargetReference` có rule, parser MQTT và EEFP có giám sát: toàn bộ quyết định chỉ đến từ không gian ẩn `μ (48D)` của Encoder và sai số tái tạo của Decoder qua thống kê Kish-Hotelling, cho `MCC = 0.9842` (`t4`) và `0.9296` (`Exp 1.3`).
5. Minh bạch cơ chế còn lại trong `Dual V5.3.1`: dùng 48 đặc trưng thống kê L2–L4, khởi tạo `W0` đồng đều, bước chọn siêu tham số điều chuẩn `eig_floor_flow` (`research/fit_calibrate.py`) có dùng dịch chuyển tổng hợp trên dữ liệu lành Edge để đánh giá độ nhạy (không dùng nhãn tấn công thật hay dữ liệu đích). Ở `EE S2`, đối chứng kiểm toán trên `Exp 1.3` (`194,883` gói, `CODEX_AUDIT_EE_REC_AND_EPS_ABLATION.json`) xác nhận cả ngưỡng cắt thưa đồ thị `1e-6` (`eps=0.0` vs `1e-6`, nâng bỏ qua Decoder `46.24% → 76.70%`) lẫn trọng số cập nhật `Rec-AT = 0` trên `2,731` luồng thoát sớm đã chạy Decoder (vs trọng số mềm) và `EE OFF` đều cho **`0 / 194,883` sai khác nhãn** (toàn 8 tập lệch `1 / 2,863,502` gói với `EE OFF`).

---

## Mục 3. Chạy trên Raspberry Pi 4 nhanh đến đâu?

**Kết luận:** Trên Raspberry Pi 4 (`4× ARM Cortex-A72`, `ORT/BLAS=1`, Python `3.13.5`, ORT `1.20.1`), cấu hình mặc định **Dual V5.3.1 (`Q8_0 W8A32 + EE S2`)** đạt trung vị **`11,086.2 pkt/s`** trên `Exp 1.3` (`17.579s / 194,883` gói), **`6,968.7 pkt/s`** trên tập mù 24h `P2.6` (`233.62s / 1,628,028` gói), đỉnh RAM `VmHWM` **`99.04–189.22 MiB`**, và **`0` sai khác nhãn** so với PC x86_64. `Q8_0 (W8A32)` nén 3 mạng ONNX **`2.88×`** (`147.87 → 51.29 KiB`), `EE S2` cắt riêng thời gian Decoder **`3.65×`** (`-72.59%`), và năng lượng đo thực bằng đồng hồ KOWSI đạt **`0.4208 mJ/gói`** toàn bo mạch (**`0.1063–0.1433 mJ/gói`** phần tăng thêm của IDS).

### Bảng 3. Tốc độ, RAM và độ ổn định đo trực tiếp trên Raspberry Pi 4 (`admin@Ras4`, `ORT/BLAS=1`)

| Tập & Cấu hình trên Pi 4 (ORT/BLAS=1) | Wall (s) | Throughput (pkt/s) | Peak RSS VmHWM (MiB) | Bỏ qua Decoder | Nhiệt độ / Rơi gói / Lệch PC |
| --- | --- | --- | --- | --- | --- |
| Exp 1.3 (194,883 gói, 3 lượt) — FP32 — EE OFF | 18.5995 (18.490–18.638) | 10,477.9 | 117.043 | 0.00% | 39.9–44.3°C (0x0); 0 lệch PC (0) |
| Exp 1.3 (194,883 gói, 3 lượt) — FP32 — EE S2 | 17.5844 (17.486–17.600) | 11,082.8 | 116.992 | 76.41% | 39.9–44.3°C (0x0); 0 lệch PC (0) |
| Exp 1.3 (194,883 gói, 3 lượt) — Q8_0 (W8A32) — EE OFF | 18.5374 (18.494–18.552) | 10,513.0 | 117.309 | 0.00% | 39.9–44.3°C (0x0); 0 lệch PC (0) |
| Exp 1.3 (194,883 gói, 3 lượt) — Q8_0 (W8A32) — EE S2 [Mặc định] | 17.5789 (17.486–17.585) | 11,086.2 | 117.078 | 76.70% | 39.9–44.3°C (0x0); 0 lệch PC (0) |
| Exp 1.1b (13,012 gói, 3 lượt) — FP32 — EE OFF | 1.6985 (1.690–1.774) | 7,660.9 | 98.855 | 0.00% | 39.9–44.3°C (0x0); 0 lệch PC (0) |
| Exp 1.1b (13,012 gói, 3 lượt) — FP32 — EE S2 | 1.7025 (1.702–1.705) | 7,643.1 | 98.887 | 0.06% | 39.9–44.3°C (0x0); 0 lệch PC (0) |
| Exp 1.1b (13,012 gói, 3 lượt) — Q8_0 (W8A32) — EE OFF | 1.6978 (1.697–1.704) | 7,664.2 | 99.035 | 0.00% | 39.9–44.3°C (0x0); 0 lệch PC (0) |
| Exp 1.1b (13,012 gói, 3 lượt) — Q8_0 (W8A32) — EE S2 [Mặc định] | 1.7024 (1.699–1.711) | 7,643.2 | 99.043 | 0.06% | 39.9–44.3°C (0x0); 0 lệch PC (0) |
| P2.6 Tập mù 24h + 8 tấn công (1,628,028 gói, 1 lượt) | 233.62 | 6,968.7 | 189.219 | 15.34% | 39.4→43.3°C (0x0); 1 lượt khóa mù |
| P2.8 Live 31.1 phút có 4 flood (447,033 gói, 1 lượt) | 1868.5 (CPU 64.6s) | 239.2 (live)* | 116.801 | 85.44% | 36.5→45.2°C (0x0); drop 3.93% ker / 0 q; 0 lệch offline |

*Nguồn & siêu dữ liệu:* Phiên bản `Dual V5.3.1`, ngày đo `30/12/2026` trên `admin@Ras4` (`aarch64`). `Exp 1.3` & `Exp 1.1b`: 3 lượt ghép cặp luân phiên xuôi–ngược (`BENCHMARK_EXP13_RPI4.json`, `BENCHMARK_EXP11B_RPI4.json`, `RPI4_ARM64_VS_PC_PARITY.json`); `P2.6`: 1 lượt khóa mù (`P26_BLIND_24H_EVAL_REPORT.json`); `P2.8`: 1 phiên live `1,868.9s` (`P28_LIVE_31MIN_REPORT.json`, `*throughput live` giới hạn bởi nhịp đến gói thực tế, thời gian CPU thực dùng chỉ `64.6s`, độ trễ phát hiện `0.13s–1.23s`).

**Giải thích ngắn (gồm phân rã CPU `P2.2` và năng lượng `P2.7` đo trực tiếp trên Pi 4):**
- **Lượng tử hóa `Q8_0 (W8A32, block_size=16)`:** nén trọng số `int8` + `scale FP32` theo khối và giải lượng tử sang `FP32` khi suy luận (không phải `W8A8`); giảm **`65.3%`** dung lượng ONNX (`2.88×`) mà không tuyên bố giảm RAM hay tăng tốc `2.88×`.
- **Phân rã CPU từng tầng trên Pi 4 (`rpi4_stage_profile_exp13.json`, `Exp 1.3`, lặp `1` lượt):** `EE S2` bỏ qua thực sự `76.70%` hàng Decoder (`45,401 / 194,883` gói chạy Decoder), giảm riêng thời gian **Decoder `72.59%`** (`0.923s → 0.253s`, nhanh hơn **`3.65×`**) và giảm tổng **3 mạng ONNX `33.44%`** (`1.998s → 1.330s`, nhanh hơn **`1.50×`**). Toàn pipeline chỉ giảm `5.17%–5.49%` vì đọc PCAP (`24.35%`) và trích 48 đặc trưng bằng Python (`47.07%`) chiếm **`71.42%`** tổng CPU.
- **Năng lượng thực đo trên Pi 4 (`rpi4_energy_measurement.json`, đồng hồ KOWSI USB-C, 4 vòng `Exp 1.3` = `779,532` gói / `72.11s` = `10,810.0 pkt/s`, `38.46°C → 43.82°C`):** tải nền rảnh `P_idle = 3.0–3.4 W`; khi chạy IDS đo **`5.363 V × 0.848 A = 4.549 W`** (`75 mWh / 63s`), tương ứng **`0.4208 mJ/gói`** toàn bo mạch và **`0.1063–0.1433 mJ/gói`** phần tăng thêm của IDS (`ΔP = 1.15–1.55 W`).
- **Độ trễ live & khớp chéo kiến trúc:** Trong phiên live `P2.8` (`31.1 phút`), độ trễ phát hiện thực từ gói tấn công đầu tiên tới lúc xả cảnh báo trên Pi 4 là `0.131s` (`udp_flood`), `0.316s` (`publish_flood`), `1.210s` (`mqtt_malformed_fuzz`), `1.228s` (`connect_flood`), khớp **`0 / 447,033`** lệch nhãn với offline; ARM64 vs PC x86_64 khớp **`0 / 207,895`** (`max |Δscore| ≤ 4.37e-6`); checkpoint pause/resume `10,000` gói trên Pi 4 khớp bit-exact.

---

## Mục 4. Còn hạn chế gì?

**Kết luận:** Phiên bản **Dual V5.3.1** đã giải quyết triệt để vấn đề rule báo động, rule chọn gói AT và đã hoàn tất toàn bộ các phép đo thực nghiệm trên Pi 4 & PC (`P2.2`, `P2.5` 3 seed trọn chuỗi, `P2.6` tập mù 24h, `P2.7` năng lượng, `P2.8` live 31.1 phút), không còn hạng mục chưa đo. Tuy nhiên, vẫn còn **6 phát hiện thực nghiệm và giới hạn thuật toán** cần công khai trung thực.

### Bảng 4. Tổng hợp 6 phát hiện thực nghiệm và hạn chế còn tồn tại của Dual V5.3.1

| Hạn chế / Phát hiện thực nghiệm | Trạng thái | Số liệu đo thực tế / Phạm vi ảnh hưởng |
| --- | --- | --- |
| Lưu ý thu mẫu tập mù 24 giờ (P2.6) | ĐÃ ĐO (1 lượt duy nhất) | 26 PCAP khóa SHA-256 (1,628,028 gói, 0 loopback, 50/50 luồng kiểm toán PASS): MCC=0.9651, Macro-recall=100.00% (8/8 tấn công, 0 FN), FPR=1.06% (24h lành FPR=1.01%, theo giờ 0.06%–2.20%). Công khai minh bạch: PC phát cảm biến bị sleep 45.2 phút (07:53:37–08:38:50 ngày 29/12, ~23.25h MQTT hoạt động + reconnect 12 client; FPR hai giờ này là 1.79% và 1.71%). |
| Rơi gói kernel & lỗi queue.Empty ở live flood (P2.8) | ĐÃ ĐO (31.1 phút live) | Phiên live 1,868.9s trên Pi 4 (4 đợt flood: publish_flood 164,950 & udp_flood 306,100): MCC=0.9601, Macro-recall=98.95%, FPR=5.61%, độ trễ phát hiện 0.13s–1.23s, 0 queue drops (max depth 24,874), 0/447,033 lệch live vs offline. Tuy nhiên: (1) dưới đỉnh UDP flood >10,000 pkt/s kèm ghi PCAP qua tee, tcpdump rơi 18,270/465,319 gói ở kernel (3.93%); (2) FPR gói lành xen kẽ lúc flood tăng cục bộ 71.75% vs 0.88% lúc yên tĩnh; (3) ids.py --stdin-pcap bản khóa V5.3.1 văng _queue.Empty khi lặng >1s nên chạy qua wrapper bọc nguyên engine đóng băng. |
| Độ biến thiên 3 seed huấn luyện trọn chuỗi (P2.5) | ĐÃ ĐO (3 seed: 104, 202, 303) | Huấn luyện lại đủ 40–60 epoch → ONNX → hiệu chuẩn Edge → Q8_0 W8A32 + EE S2 trên 3 seed độc lập (không chạm bản đóng băng): tau_kjoint = 7.9899 ± 0.2708 (N2_holdout FPR = 0.95% ± 0.09%). Trên t4_blind_8h: MCC = 0.9852 ± 0.0011, F1 = 99.36% ± 0.05%, FPR = 1.68% ± 0.12% (3/3 seed 0 FN). Trên Exp 1.3: MCC = 0.9416 ± 0.0121, F1 = 99.33% ± 0.13%, Macro-recall = 99.12% ± 0.55%, FPR = 7.07% ± 3.09% (3.53%–9.24%, 3/3 seed <10%; lưu ý độ dao động FPR ±3.09 đpt trên Exp 1.3). |
| Khởi động đúng lúc đang bị tấn công (Attack-at-start) | Hạn chế thuật toán đã đo | Do cửa sổ đầu W0 dùng trọng số đồng đều: khi khởi động lại tại cửa sổ tấn công ≥50% (V5.1.1), FPR tăng 99.97%–100% trên 4 tập dev và Recall giảm còn 56.8%–87.0%. Cần khởi động trong pha bình thường. |
| Chuyển nhiều miền đột ngột không reset | Hạn chế thuật toán đã đo | Khi chạy liên tiếp 5 miền không reset (V5.1.1), AT khóa học để chống đầu độc nên FPR = 100% ở 4 miền sau (Recall 99.99%). Mở khóa tự động (P3a/P3c) kéo FPR thuần lành xuống 2.62% nhưng làm tấn công kéo dài đầu độc AT (Exp 1.3 Recall tụt còn 39.05%). Khi di dời sang mạng mới cần reset AT. |
| Tấn công sai cú pháp MQTT & đặc trưng thủ công | Đánh đổi sau bỏ rule | Do loại bỏ parser MQTT và cờ lỗi cú pháp, chỉ dùng 48 đặc trưng thống kê L2–L4, kịch bản mqtt_malformed_fuzz trên Exp 1.2b còn sót 6,554/11,517 gói (Recall 43.09%; trên P2.6 và P2.8 đạt 100.00% và 98.14%). Ở EE S2, luồng thoát sớm nhận trọng số cập nhật Rec-AT = 0 (lệch 1/2,863,502 gói so với EE OFF). |

*Nguồn & siêu dữ liệu:* Tổng hợp từ `P25_MULTISEED_V531_REPORT.json`, `P26_BLIND_24H_EVAL_REPORT.json`, `P28_LIVE_31MIN_REPORT.json`, `V531_PER_ATTACK_METRICS.json` (`30/12/2026`), và biên nhận kiểm chứng ổn định AT `dual_v511_20261230_1805` / `dual_v512_p3c_rebaseline_20261230_1823` (`30/12/2026`).

**Giải thích ngắn:** Ba mục đầu công khai minh bạch kết quả & điểm nhạy cảm của các phép đo mới: `P2.6` (PC sleep `45.2 phút`), `P2.8` (`3.93%` rơi ở kernel dưới đỉnh `>10k pkt/s` UDP flood + lỗi `_queue.Empty` ở `ids.py --stdin-pcap` khi lặng `>1s`), và `P2.5` (3/3 seed đều đạt `FPR < 10%` và `MCC ≥ 0.93`, nhưng FPR trên `Exp 1.3` dao động `±3.09 đpt` giữa các seed). Ba mục cuối là đánh đổi bản chất của phát hiện bất thường không giám sát, không dùng luật giao thức.

---

## Phụ lục A — Bảng kiểm kê đầy đủ 18 nhóm điều kiện viết tay (Việc 1 tại `6f249cc`) & trạng thái ở Dual V5.3.1

| Tệp và số dòng (bản cũ 6f249cc) | Điều kiện viết tay | Ngưỡng / giá trị | Tác dụng tại 6f249cc | Trạng thái ở Dual V5.3.1 |
| --- | --- | --- | --- | --- |
| drift/target_reference.py 153–160, 175–180 | Cổng vào MQTT _collect_members: enabled, not hard[j], raw[j,26] != 0, core_allowed(pid, now), not risk(sid, now), status hợp lệ, not (closed and not disconnect), có group | status ∈ {'mqtt_valid', 'tcp_control_no_payload'}; key = (version or 4, role, flags, raw[j,12]>0) | Lọc gói cho cả hai việc: chấm điểm theo TargetReference lẫn thu mẫu học AT. Bị can thiệp khi --at-gate off. | ĐÃ XÓA BỎ HOÀN TOÀN |
| drift/target_reference.py 160–174 | Một trong 3 đường xác nhận phiên MQTT: (a) has_handshake, (b) midstream_ok, (c) midstream_qos0_ok | (a) version ∈ {3,4}, connect & accepted & publish, msg≥3, cli≥2, srv≥1; (b) adaptive, version ∈ {None,3,4}, publish, msg≥10, cli≥3, srv≥3; (c) adaptive, không connect/syn_seen/closed, publish, msg≥3, cli≥3, active_elapsed≥2.0s, wildcard=0; tốc độ ≤20.0 tin/s | Quyết định gói MQTT nào được phép đi vào _collect_members để học và chấm theo tham chiếu đích. Bị bỏ khi --at-gate off. | ĐÃ XÓA BỎ HOÀN TOÀN |
| drift/target_reference.py 182–225 | Chỉ chấm bằng TargetReference khi khóa key đã có active (và lấy min(local, anchor_local) nếu có anchor_state) | score = max(channels/cuts); used=True chỉ khi active != None | Gói qua cổng chưa chắc được chấm lại; chỉ khi tham chiếu đã triển khai mới ghi đè nhãn. | ĐÃ XÓA BỎ HOÀN TOÀN |
| drift/target_reference.py 226–247; ../config.yaml 34–48 | Điều kiện thu mẫu AT sau khi đã cố định quyết định hiện tại | source_alarm_mass ≥ 0.50; collect_gate ≤ 2.0 (adaptive, 1.0 nếu tắt); tối đa 8 mẫu/phiên, 32 mẫu/actor (128 cho ngoại lệ 1 gateway sạch at_v2, hard_ratio≤0.02, ≥4 phiên); rows_per_block=128; min_taken=8 (at_v2 sạch) hoặc 16 | Lọc mẫu đưa vào bộ đệm blocks cho lần khớp AT kế tiếp. Vẫn còn hoạt động khi --at-gate off. | Thay bằng F3 Kish-Hotelling (0 rule chọn mẫu) |
| drift/target_reference.py 95–138, 249–263; ../config.yaml 34–48 | Điều kiện tạo mới, nâng cấp và làm mới tham chiếu TargetReference.fit | 3 khối khởi tạo (bootstrap), 6 khối đầy đủ, chu kỳ refresh_windows=32; min_fit/cal/val = 8/8/8 (bootstrap sạch ≤0.02) hoặc 48/32/16 (full sạch) hoặc 64/64/32 (mặc định); min_actors=3, max_actor_share=0.40, min_sessions=3 (adaptive); ngoại lệ 1 gateway sạch ≥4 phiên và sess_share≤0.40 | Kiểm soát thời điểm triển khai AT và chống mất đa dạng/độc quyền một actor. Vẫn còn hoạt động khi --at-gate off. | Thay bằng F3 Kish-Hotelling (0 rule chọn mẫu) |
| drift/target_reference.py 141–151; ../config.yaml 46–51 | Hiệu chuẩn 3 kênh, kiểm định khối sau và chống co/giãn ngưỡng | quantile=0.9966667, nhân [1.10, 1.15, 1.0], sàn [1e-5, 0.50, 0.25] (adaptive); từ chối nếu outside > validation_tail (0.10); chống co/giãn: max_expansion=1.25, min_contraction=0.98, anchor_floor=0.95 | Cố định ngưỡng cắt AT 3 kênh và giới hạn biên độ dịch chuyển khi cập nhật. Vẫn còn hoạt động khi --at-gate off. | Thay bằng F3 Kish-Hotelling (0 rule chọn mẫu) |
| protocol/behavior.py 137–161; behavior_profile.json 2–4 | Đánh dấu rủi ro nhóm _unclean: phiên có CONNECT + PUBLISH, đóng TCP nhanh không DISCONNECT, lặp lại | duration ≤ 5.088804244995117s; ≥3 phiên trong 30.0s; giữ risk_until = now + 30.0s | Độc lập với BehaviorScorer đã tắt; gây risk(sid, now)=True. Trả False khi --at-gate off. | ĐÃ XÓA BỎ HOÀN TOÀN |
| protocol/behavior.py 184–190 | core_allowed(pid, now): obs['core_allowed'] và không đồng thời risk & own_unclean | own_unclean = connect & publish & closed & not disconnect | Chặn gói vào core khi nhóm bị đánh dấu rủi ro và chính phiên đóng bất thường. Trả True khi --at-gate off. | ĐÃ XÓA BỎ HOÀN TOÀN |
| protocol/behavior.py 163–181; protocol/mqtt_behavior.py 106–109 | stable_cohort(sid, now): chọn cohort ổn định (bắt tay / midstream / QoS0) và chặn wildcard | Thường: connect & accepted & msg≥3 và (disconnect hoặc mở ≥5.0888s); Midstream: not closed & publish & msg≥20, tuổi ≥30s, cli≥3, srv≥3, (ping_req/res≥3 hoặc accepted); QoS0 (adaptive): msg≥5, active_elapsed≥5.0s, ≤20 tin/s; wildcard_filters==0 (adaptive) | Quyết định cohort cho bộ định tuyến routed.py và midstream_router.py. | ĐÃ XÓA BỎ HOÀN TOÀN |
| protocol/mqtt_session.py 173–182, 255–262, 359–367, 396 | Trạng thái phân tích phiên MQTT và cờ error / core_allowed gốc | mqtt_valid cho phép; incomplete_mqtt / lỗi phân tích loại khỏi core | Cung cấp cờ đầu vào status, error, obs['core_allowed'] (không tự ép Attack ở chế độ Strict). | ĐÃ XÓA BỎ HOÀN TOÀN |
| io/session_stream.py 157–201 | session_evidence cho cờ bảo lưu cảnh báo nguồn | Transport dùng stable_cohort; MQTT cần clean_state = not (closed and not disconnect) và 1 trong 3 nhánh: (a) connect & accepted & (publish or msg≥3), (b) publish & msg≥10 & cli≥3 & srv≥3, (c) QoS0 không connect/syn/closed, publish & msg≥3 & cli≥3, active_elapsed≥2.0s, ≤20 tin/s, wildcard==0 | Xác định gói có bị đưa vào nhánh source_union trong routed.py hay không (ngưỡng hơi khác _collect_members). Vẫn còn hoạt động khi --at-gate off. | ĐÃ XÓA BỎ HOÀN TOÀN |
| ../run_v8_edge.py 10–13; drift/routed.py 131–139 | preserve_unverified_source_alerts: source_union = ~session_evidence & base['source_attack'] | Bật mặc định trong run_v8_edge.py; ghi đè pred[source_union] = True, score = max(score, fixed), scorer='unverified_source_union' | Giữ cảnh báo của GAN-VAE nguồn khi phiên thiếu bằng chứng xác thực (không tự sinh nhãn nếu mô hình nguồn không báo). Vẫn còn hoạt động khi --at-gate off. | ĐÃ XÓA BỎ HOÀN TOÀN |
| drift/routed.py 71–130; drift/midstream_router.py 36–52 | Chọn đường base / protected / midstream, ngân sách đuôi và own_risk | nominal_budget = 3 × (1 − quantile); clean_coverage_windows ≥ 3 để khóa trusted_target; khi risk=True lấy hợp base['attack']; protected['attack'] và max(score) | Điều phối giữa mô hình gốc và tham chiếu thích nghi (không tự sinh nhãn ngoài mô hình). | ĐÃ XÓA BỎ HOÀN TOÀN |
| drift/causal_reference.py 25–27, 51–78, 102–124 | LifecycleIDS: lọc mẫu known & ~risk, kiểm soát đa dạng, đóng băng own_risk, rollback | minimum_context_mass=0.85; freeze_windows=3; candidate_ttl=3; max_divisor_expansion=1.25; max_session_share=0.25; max_anchor_outlier_mass=0.20 | Hoãn, kiểm định lại hoặc hoàn tác tham chiếu vòng đời (physical_reference / midstream_reference). | ĐÃ XÓA BỎ HOÀN TOÀN |
| io/session_stream.py 208–256; early_exit/diversity.py 145–165; early_exit/early_diverse.py 239–274 | Điều kiện cho phép chấm DiversityExit (TLS/HTTP/RTP/QUIC/DTLS) | HTTP: bulk≥128, tỷ lệ ≥90%, chiều ngược ≤5; RTP: n≥128, good≥99%, tuổi ≥1.0s; QUIC: header≥1 & n≥3; DTLS: records≥2 & n≥3; nhánh đầy đủ dùng score ≤ 1 | Vẫn chạy vae.decode ngay cả khi --disable-early-exit (diversity_full_normal). | ĐÃ XÓA BỎ HOÀN TOÀN |
| drift/media_target.py 108–115; io/session_stream.py 281–286 | Cổng media riêng (MediaTarget.eligible) | valid & envelope.permits, tuổi ≥2s, n≥128, pat≥2, pmts≥2, pes≥32, hết chặn, good≥99.5% | Chấm lại theo tham chiếu MPEG-TS (ghi sau MQTT). | ĐÃ XÓA BỎ HOÀN TOÀN |
| io/session_stream.py 276–286, 317–320 | Ghi đè nhãn & scorer khi target_used hoặc media_used | attack = (score > 1.0) | Nhãn và scorer cuối cùng được cập nhật theo điểm tham chiếu đích. | ĐÃ XÓA BỎ HOÀN TOÀN |
| early_exit/conformal_eefp.py 375–386, 412–421; early_exit/early_diverse.py 197 | Điều kiện thoát sớm EEFP Exit-1 & Exit-2 *(chỉ khi early_exit=True)* | p_val vs α, u vs (tau_low, tau_high) theo ε; Exit-2 xét thêm own_risk và normal_ok | Chỉ chạy ở cấu hình mặc định có bật EE; bị tắt khi --disable-early-exit trong thí nghiệm A–F. | Thay bằng EE S2 không giám sát |

*Nguồn & siêu dữ liệu:* Kiểm toán mã nguồn tại `commit 6f249cc` ngày `28/12/2026` (`reports/receipts/review_lan_3_ablation/VIEC1_HANDCRAFTED_CONDITIONS.md`); đối chiếu xóa bỏ tại `Dual V5.3.1` (`verify_package.py` PASS, `AST=0`, ngày `30/12/2026`).

## Phụ lục B — Đối chiếu các phiên bản lịch sử (`d6e5793`, `6f249cc`) và lượng tử hóa / EE của Dual V5.3.1

| Phiên bản / Cấu hình & Phạm vi tập | Phân loại rule (theo Nhận xét lần 3) | FP | FN | MCC | F1 | FPR | Dung lượng ONNX |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V8.5.3 Q8_0 (d6e5793 — t4_blind_8h) | Còn rule báo động (lịch sử trước 27/12) | 19,866 | 428 | 0.9670 | 98.57% | 3.68% | 64.59 KiB |
| V8.5.3 FP32 Strict+WinDisjoint (6f249cc — 4DS) | Đã bỏ rule báo động, còn rule chọn gói cho AT | 18,848 | 2,781 | 0.9642 | 97.86% | 2.54% | 182.33 KiB |
| V8.5.3 FP32 Strict+WinDisjoint (6f249cc — t4_blind_8h) | Đã bỏ rule báo động, còn rule chọn gói cho AT | 8,532 | 48,466 | 0.9090 | 95.80% | 1.58% | 182.33 KiB |
| V8.5.3 FP32 Strict+WinDisjoint (6f249cc — Exp 1.3) | Đã bỏ rule báo động, còn rule chọn gói cho AT | 2,388 | 10,981 | 0.7258 | 96.02% | 10.54% | 182.33 KiB |
| Dual V5.3.1 FP32 — EE OFF (8 tập lịch sử) | Không rule báo động / AT / MQTT / 1-NN | 41,086 | 16,624 | 0.95959 | 98.1313% | 3.0854% | 147.87 KiB |
| Dual V5.3.1 FP32 — EE S2 (8 tập lịch sử) | Không rule báo động / AT / MQTT / 1-NN | 41,068 | 16,640 | 0.95959 | 98.1313% | 3.0840% | 147.87 KiB |
| Dual V5.3.1 Q8_0 (W8A32) — EE OFF (8 tập) | Không rule báo động / AT / MQTT / 1-NN | 40,446 | 17,049 | 0.95973 | 98.1376% | 3.0373% | 51.29 KiB (2.88×) |
| Dual V5.3.1 Q8_0 (W8A32) — EE S2 [Chính thức] | Không rule báo động / AT / MQTT / 1-NN | 40,447 | 17,049 | 0.95973 | 98.1376% | 3.0374% | 51.29 KiB (2.88×) |
| Dual V5.3 W8A8 Dynamic [Đối chứng lượng tử] | Không rule báo động / AT / MQTT (rớt 7/8 <10%) | 48,277 | 12,801 | 0.95735 | 98.0293% | 3.6254% | — |

*Nguồn & siêu dữ liệu:* `V853_AT_OPT_VERIFY.json` (`d6e5793`, `23/12/2026`), `V853_STRICT_PURE_AI_FULL_SUITE.json` (`6f249cc`, `28/12/2026`), `V53_Q80_SUMMARY.json` (`Dual V5.3.1`, `30/12/2026`, lặp `1` lượt). Đối chứng `W8A8 Dynamic` tăng `+7,191` FP và rớt xuống `7/8` tập `<10%`, khẳng định lựa chọn `Q8_0 (W8A32)`.

## Phụ lục C — Chuỗi khóa toàn vẹn SHA-256 & đường dẫn biên nhận

| Hạng mục khóa toàn vẹn & Biên nhận đối chiếu | Giá trị / SHA-256 / Đường dẫn trên GitHub |
| --- | --- |
| Gói triển khai RPi4 Dual V5.3.1 (273,891 B, 27 tệp) | 3cc1814bdb6759661bad12f7a433de8b31bf6278c6cf450733550399cc58adc8 |
| RELEASE_LOCK.json (26 tệp mã & artifact) | f031d868d84fa0aa9ce3f79d9d373d524ecdb1eac7451996feba00a30d93a831 |
| DUAL_V531_MANIFEST.json | 826257adf768af1ef5bfc0193c72662a20778e1019c320e9d02a1bb5b6f5ba84 |
| PREDICTIONS_LOCK.json V5.3 (48 tệp NPZ, 8 tập) | bc6e66f19bf28c2548fe3016fbebdd03ef997cab7a7ddfa4b767dba7de921839 |
| PREDICTIONS_LOCK.json V5.0.1 Clean (AT nền đóng băng) | 4c7fba68b1cab519cda002a1990a9ffc98957f2aca7c3a059126b9d7330f724b |
| Kiểm chứng trên Pi 4 (verify_package.py + Checkpoint + Parity) | PASS: 26/26 hash, AST=0, 0 lịch refresh, 0/207,895 lệch nhãn ARM64 vs PC |
| Đo năng lượng Pi 4 (KOWSI USB-C meter + ảnh bằng chứng) | reports/receipts/dual_v531_rpi4_20261230/rpi4_energy_measurement.json; photo SHA-256: 269c433e5050889d037c3fba... |
| Phân rã CPU từng tầng trên Pi 4 (Exp 1.3) | reports/receipts/dual_v531_rpi4_20261230/rpi4_stage_profile_exp13.json |
| Tập mù 24h P2.6 LOCK.json & predictions.npz (1,628,028 gói) | LOCK: 8ada14b21b3da0a82629df9c...; PRED: f1bbe7453fd4910040775979... (reports/receipts/dual_v531_rpi4_20261230/P26_*) |
| Phiên live 31.1 phút P2.8 PCAP & phân tích (447,033 gói) | PCAP: 1ddd087bb1b19abeb4a1c5fa...; 0/447,033 lệch live vs offline (reports/receipts/dual_v531_rpi4_20261230/P28_*) |
| Độ biến thiên 3 seed P2.5 (seeds 104, 202, 303 trọn chuỗi) | reports/receipts/dual_v531_rpi4_20261230/P25_MULTISEED_V531_REPORT.json (t4 MCC=0.9852±0.0011; Exp1.3 MCC=0.9416±0.0121) |
| Đối chứng kiểm toán EE S2 (ngưỡng đồ thị 1e-6 & trọng số Rec-AT) | reports/receipts/dual_v531_rpi4_20261230/CODEX_AUDIT_EE_REC_AND_EPS_ABLATION.json (Exp 1.3: 0/194,883 lệch nhãn ở cả 4 nhánh; eps=1e-6 tăng Decoder skip 46.24%→76.70%) |
| Việc 1 & Việc 2 (bản cũ 6f249cc + 12 tệp predictions.csv.gz) | reports/receipts/review_lan_3_ablation/ (VIEC1_HANDCRAFTED_CONDITIONS.md, VIEC2_ABLATION_AG_REPORT.json, predictions_gz/*.csv.gz) |
