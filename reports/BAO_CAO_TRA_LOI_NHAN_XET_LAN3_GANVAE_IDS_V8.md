# BÁO CÁO TRẢ LỜI NHẬN XÉT LẦN 3 — KHÓA LUẬN GAN-VAE IDS V8

**Trạng thái hoàn thành theo từng việc (Nhận xét lần 3 ngày 28/12/2026):**
- **Việc 1 (Liệt kê điều kiện viết tay tại `6f249cc`):** **Xong** — kiểm kê 18 nhóm điều kiện (`outputs/review_lan_3_ablation/VIEC1_HANDCRAFTED_CONDITIONS.md`); sau đó đã loại bỏ toàn bộ ở phiên bản mới **Dual V5.3.1**. (Tóm tắt tại Phụ lục A).
- **Việc 2 (Ablation A–G trên `t4_blind_8h` và `Exp 1.3`):** **Xong** — khớp mốc A `no_ee` (`655,099 / 8,532 / 530,710 / 43,106`), đủ 12 tệp `.csv.gz` (`outputs/review_lan_3_ablation/VIEC2_ABLATION_AG_REPORT.md`, `predictions_gz/`). (Trình bày tại Mục 2).
- **Việc 3 (Viết lại báo cáo đúng 4 câu hỏi trọng tâm):** **Xong 100%** — đã hoàn tất đo thực tế trên Raspberry Pi 4 cho toàn bộ các mục còn thiếu (phân rã CPU `P2.2`, năng lượng J/gói `P2.7`, đánh giá mù 1 lần duy nhất tập 24h + 8 tấn công mới `P2.6`, và phiên live 31.1 phút có flood & đo rơi gói `P2.8`), chỉ dùng số liệu bản đóng băng **Dual V5.3.1 (`Q8_0 W8A32 + EE S2`)** trong phần chính; toàn bộ số bản cũ và SHA-256 chuyển sang Phụ lục.

---

## Mục 1. Hệ thống phát hiện tốt đến đâu, loại tấn công nào còn sót?

**Kết luận:** Trên 8 tập đối chứng lịch sử (`2,863,502` gói có nhãn hợp lệ), phiên bản đóng băng **Dual V5.3.1 (`Q8_0 W8A32 + EE S2`, không rule phát hiện tấn công, không parser/cổng MQTT, không EEFP có giám sát)** đạt `8/8` tập `FPR < 10%`, tổng hợp **`MCC = 0.9597`**, **`F1 = 98.14%`**, **`Recall = 98.89%`**, **`FPR = 3.04%`**. Khi mở **đánh giá mù 1 lần duy nhất** trên tập độc lập 24h + 8 tấn công mới (`P2.6`, `1,628,028` gói trên Pi 4), mô hình đạt **`MCC = 0.9651`**, **`Macro-recall = 100.00%`** (`0` FN trên cả 8 loại tấn công), **`FPR = 1.06%`** (`24h` lành `FPR = 1.01%`). Trong phiên chạy live 31.1 phút có 4 đợt flood (`P2.8`, `447,033` gói), mô hình đạt **`MCC = 0.9601`**, **`Macro-recall = 98.95%`**, **`FPR = 5.61%`**. Tấn công còn sót chủ yếu nằm ở `mqtt_malformed_fuzz` trên tập lịch sử `Exp 1.2b` (`43.09%`, `6,554` FN) và pha `P4` trên `IDS2020` (`86.46%`, `6,458` FN).

### Bảng 1. Hiệu năng Dual V5.3.1 (`Q8_0 W8A32 + EE S2`) trên 8 tập đối chứng lịch sử

| Tập dữ liệu (không phải tập mù) | TP | FP | TN | FN | MCC | Macro-recall | F1 | FPR |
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
| [TẬP MÙ ĐỘC LẬP] P2.6 24h + 8 tấn công mới (1 lượt trên Pi 4) | 235,816 | 14,708 | 1,377,504 | 0 | 0.9651 | 100.00% | 96.98% | 1.06% |
| [LIVE 31 PHÚT] P2.8 trực tiếp có 4 đợt flood (Pi 4 wlan0) | 397,224 | 2,753 | 46,357 | 699 | 0.9601 | 98.95% | 99.57% | 5.61% |

*Chú thích:* Nguồn `V531_PER_ATTACK_METRICS.json` & `V53_Q80_SUMMARY.json` (khóa dự đoán trước nhãn `bc6e66f1...`, ngày đo `30/12/2026`). `*Macro-recall` chỉ định nghĩa trên từng tập có phân loại kịch bản/pha (`Exp 1.1b` thuần lành không có lớp tấn công). Tất cả 8 tập là **tập đối chứng lịch sử**, không gọi là tập mù.

**Giải thích ngắn về các loại tấn công còn sót:**
- `Exp 1.2b` (`7,612` FN): chủ yếu ở `mqtt_malformed_fuzz` (`6,554/11,517` FN, Recall `43.09%`), do hệ thống đã bỏ hoàn toàn parser MQTT và cờ lỗi cú pháp (`mqtt.invalid_header`); các kịch bản còn lại đạt `95.34%–100.00%` (`publish_flood`, `tcp_syn_flood`, `udp_flood_portscan` đều `100.00%`).
- `IDS2020` (`8,446` FN): chủ yếu ở pha `P4` (`6,458/47,690` FN, `86.46%`) và `P1` (`1,871/49,892` FN, `96.25%`); `P2` đạt `99.54%`, `P3` đạt `98.06%`.
- `Exp 1.3` (`892` FN): sót nhẹ rải rác ở `subscribe_wildcard` (`334`, `97.75%`), `connect_flood` (`221`, `98.26%`), `mqtt_malformed_fuzz` (`173`, `98.34%`), `mqtt_bruteforce` (`139`, `98.46%`), `slowite_dos` (`25`, `98.85%`); ba kịch bản flood (`publish_flood`, `tcp_syn_flood`, `udp_flood_portscan`) đạt `100.00%`.
- `GothX` (`99` FN): tập trung ở pha `P1` (`92/1,093`, `91.58%`) và `P2` (`7/7,287`, `99.90%`); `P3` đạt `100.00%`. Riêng `t4_blind_8h`, `Edge` và `MQTTset` có **`0` FN**.

---

## Mục 2. Kết quả đến từ rule hay từ GAN-VAE? (Kết quả Việc 2 & giải pháp mới)

**Kết luận:** Thí nghiệm A–G trên bản cũ `commit 6f249cc` xác nhận nhận xét của Thầy: ở bản cũ, cổng rule chọn gói AT đóng góp rất lớn (tắt cổng `A → D` làm `MCC` rớt từ `0.9172 → 0.7268` trên `t4_blind_8h` và `0.7232 → 0.4709` trên `Exp 1.3`). Ở phiên bản mới **Dual V5.3.1**, nhóm đã loại bỏ hoàn toàn các rule chọn gói AT, parser MQTT, cổng dịch vụ và kênh 1-NN, chỉ giữ lại GAN-VAE (Encoder + Decoder) kết hợp thống kê Kish-Hotelling — kết quả đạt `MCC = 0.9842` (`t4_blind_8h`) và `0.9296` (`Exp 1.3`), chứng minh năng lực phát hiện thực sự đến từ biểu diễn GAN-VAE.

### Bảng 2a. Ablation A–G (bản cũ `6f249cc`, `--disable-early-exit`) và đối chứng Dual V5.3.1 trên `t4_blind_8h`

| Cấu hình | TP | FP | TN | FN | MCC | Macro-recall |
| --- | --- | --- | --- | --- | --- | --- |
| A. Có rule chọn gói, đủ ba kênh (6f249cc) | 655,099 | 8,532 | 530,710 | 43,106 | 0.9172 | 84.14% |
| B. Có rule chọn gói, chỉ kênh neural (6f249cc) | 603,538 | 8,412 | 530,830 | 94,667 | 0.8418 | 58.71% |
| C. Có rule chọn gói, chỉ kênh nn (6f249cc) | 544,157 | 4,089 | 535,153 | 154,048 | 0.7704 | 64.31% |
| D. Tắt rule chọn gói, đủ ba kênh (6f249cc) | 516,361 | 8,195 | 531,047 | 181,844 | 0.7268 | 38.31% |
| E. Tắt rule chọn gói, chỉ kênh neural (6f249cc) | 507,112 | 8,048 | 531,194 | 191,093 | 0.7156 | 36.47% |
| F. Tắt rule chọn gói, chỉ kênh nn (6f249cc) | 391,613 | 3,517 | 535,725 | 306,592 | 0.5896 | 24.86% |
| G. Chỉ rule: báo mọi gói ngoài nhóm AT của A | 698,205 | 19,698 | 519,544 | 0 | 0.9680 | 100.00% |
| Báo tấn công tất cả (Always-Attack) | 698,205 | 539,242 | 0 | 0 | 0.0000 (N/A) | 100.00% |
| Dual V5.3.1 (Q8_0 + EE S2, đã bỏ sạch rule AT & 1-NN) | 698,205 | 9,661 | 529,581 | 0 | 0.9842 | 100.00% |

### Bảng 2b. Ablation A–G (bản cũ `6f249cc`, `--disable-early-exit`) và đối chứng Dual V5.3.1 trên `Exp 1.3`

| Cấu hình | TP | FP | TN | FN | MCC | Macro-recall |
| --- | --- | --- | --- | --- | --- | --- |
| A. Có rule chọn gói, đủ ba kênh (6f249cc) | 161,142 | 2,423 | 20,232 | 11,086 | 0.7232 | 76.16% |
| B. Có rule chọn gói, chỉ kênh neural (6f249cc) | 150,850 | 2,323 | 20,332 | 21,378 | 0.6044 | 59.79% |
| C. Có rule chọn gói, chỉ kênh nn (6f249cc) | 136,203 | 1,416 | 21,239 | 36,025 | 0.5125 | 64.58% |
| D. Tắt rule chọn gói, đủ ba kênh (6f249cc) | 131,566 | 1,841 | 20,814 | 40,662 | 0.4709 | 39.23% |
| E. Tắt rule chọn gói, chỉ kênh neural (6f249cc) | 125,228 | 1,792 | 20,863 | 47,000 | 0.4360 | 31.00% |
| F. Tắt rule chọn gói, chỉ kênh nn (6f249cc) | 102,496 | 632 | 22,023 | 69,732 | 0.3642 | 27.60% |
| G. Chỉ rule: báo mọi gói ngoài nhóm AT của A | 172,228 | 1,955 | 20,700 | 0 | 0.9505 | 100.00% |
| Báo tấn công tất cả (Always-Attack) | 172,228 | 22,655 | 0 | 0 | 0.0000 (N/A) | 100.00% |
| Dual V5.3.1 (Q8_0 + EE S2, đã bỏ sạch rule AT & 1-NN) | 171,336 | 1,886 | 20,769 | 892 | 0.9296 | 98.96% |

**Giải thích ngắn (≤10 dòng theo quy tắc Việc 2):**
1. Trên bản cũ `6f249cc` (`A vs D`), rule chọn gói AT đóng góp `ΔMCC = +0.1904` trên `t4_blind_8h` (`Macro-recall 84.14% → 38.31%`) và `ΔMCC = +0.2524` trên `Exp 1.3` (`76.16% → 39.23%`).
2. Cùng bản cũ, hai kênh neural của GAN-VAE vẫn vượt trội kênh 1-NN cả khi bật cổng (`B vs C`: `t4 +0.0714`, `Exp 1.3 +0.0919` MCC) lẫn khi tắt cổng (`E vs F`: `t4 +0.1260`, `Exp 1.3 +0.0717` MCC); lưu ý C/F vẫn gọi `vae.decode` ở `DiversityExit` (`11,369` gói trên `t4`).
3. Cấu hình G (báo mọi gói ngoài nhóm AT của A) đạt `MCC = 0.9680` (`t4`) và `0.9505` (`Exp 1.3`), cho thấy ở bản cũ, bộ lọc giao thức đã gánh phần lớn bài toán phân tách (dù G vẫn phụ thuộc gián tiếp điểm nguồn để mở nhóm AT).
4. Bản mới **Dual V5.3.1** xóa sạch 1-NN, `DiversityExit`, `TargetReference` có rule, parser MQTT và EEFP có giám sát: toàn bộ quyết định chỉ đến từ không gian ẩn `μ (48D)` của Encoder và sai số tái tạo của Decoder qua thống kê Kish-Hotelling, cho `MCC = 0.9842` (`t4`) và `0.9296` (`Exp 1.3`).
5. Minh bạch thành phần điều phối còn lại trong `Dual V5.3.1`: dùng 48 đặc trưng thống kê mạng L2–L4, giả định cửa sổ đầu `W0` đồng đều khi khởi tạo, và ở `EE S2` đặt trọng số cập nhật `Reconstruction AT = 0` cho luồng đã vượt ngưỡng latent (đồng thuận `2,863,501 / 2,863,502` gói với `EE OFF`).

---

## Mục 3. Chạy trên Raspberry Pi 4 nhanh đến đâu?

**Kết luận:** Trên Raspberry Pi 4 (`4× ARM Cortex-A72`, 1 luồng `ORT/BLAS=1`, Python `3.13.5`, ORT `1.20.1`), cấu hình mặc định **Dual V5.3.1 (`Q8_0 W8A32 + EE S2`)** đạt trung vị **`11,086.2 pkt/s`** trên `Exp 1.3` (`17.579s / 194,883` gói) và **`7,643.2 pkt/s`** trên `Exp 1.1b` (`1.702s / 13,012` gói), đỉnh RAM `VmHWM` chỉ **`99.04–117.08 MiB`** (~3.1% RAM) và **`0` sai khác nhãn** so với PC x86_64. `Q8_0 (W8A32)` nén 3 mạng ONNX **`2.88×`** (`147.87 → 51.29 KiB`), còn `EE S2` bỏ qua **`76.70%`** Decoder trên `Exp 1.3` giúp giảm **`5.17%`** thời gian chạy end-to-end.

### Bảng 3. Kết quả đo ghép cặp luân phiên 3 lượt trên Raspberry Pi 4 (`admin@Ras4`, `ORT/BLAS=1`)

| Tập & Cấu hình trên Pi 4 (ORT/BLAS=1) | Wall trung vị (s) | Min–Max (s) | Throughput (pkt/s) | Peak RSS VmHWM (MiB) | Bỏ qua Decoder | Lệch nhãn vs PC |
| --- | --- | --- | --- | --- | --- | --- |
| Exp 1.3 (194,883 gói) — FP32 — EE OFF | 18.5995 | 18.490–18.638 | 10,477.9 | 117.043 | 0.00% | 0 gói |
| Exp 1.3 (194,883 gói) — FP32 — EE S2 | 17.5844 | 17.486–17.600 | 11,082.8 | 116.992 | 76.41% | 0 gói |
| Exp 1.3 (194,883 gói) — Q8_0 (W8A32) — EE OFF | 18.5374 | 18.494–18.552 | 10,513.0 | 117.309 | 0.00% | 0 gói |
| Exp 1.3 (194,883 gói) — Q8_0 (W8A32) — EE S2 [Mặc định] | 17.5789 | 17.486–17.585 | 11,086.2 | 117.078 | 76.70% | 0 gói |
| Exp 1.1b (13,012 gói) — FP32 — EE OFF | 1.6985 | 1.690–1.774 | 7,660.9 | 98.855 | 0.00% | 0 gói |
| Exp 1.1b (13,012 gói) — FP32 — EE S2 | 1.7025 | 1.702–1.705 | 7,643.1 | 98.887 | 0.06% | 0 gói |
| Exp 1.1b (13,012 gói) — Q8_0 (W8A32) — EE OFF | 1.6978 | 1.697–1.704 | 7,664.2 | 99.035 | 0.00% | 0 gói |
| Exp 1.1b (13,012 gói) — Q8_0 (W8A32) — EE S2 [Mặc định] | 1.7024 | 1.699–1.711 | 7,643.2 | 99.043 | 0.06% | 0 gói |
| Riêng 3 mạng ONNX trên Pi 4 (Exp 1.3, Q8_0 EE OFF → EE S2) | 1.998 → 1.330 | Dec: 0.923→0.253s | Nhanh hơn 1.50× (Dec 3.65×) | Python IO+Feat: 71.4% | 76.70% | Đo trực tiếp |
| Năng lượng Pi 4 (KOWSI USB-C, 5.363V×0.848A=4.549W, idle 3.0–3.4W) | 72.11s (779,532 gói) | 75 mWh / 63s | 10,810.0 | Toàn bo: 0.4208 mJ/gói | Tăng thêm ΔP: 0.1063–0.1433 mJ/gói | ĐÃ ĐO (có ảnh) |
| P2.6 Tập mù 24h + 8 tấn công mới (1,628,028 gói, 26 PCAP) | 233.62 | 39.4→43.3°C (0x0) | 6,968.7 | 189.219 | 15.34% | 1 lượt khóa mù |
| P2.8 Phiên live 31.1 phút có 4 đợt flood (447,033 gói wlan0) | 1868.5 (CPU 64.6s) | 36.5→45.2°C (0x0) | Độ trễ: 0.13–1.23s | 116.801 | 85.44% | Drop: 3.93% ker / 0 q; 0 lệch |

*Chú thích:* Nguồn `BENCHMARK_EXP13_RPI4.json`, `BENCHMARK_EXP11B_RPI4.json`, `RPI4_ARM64_VS_PC_PARITY.json`, `verify_package_rpi4.json` (ngày đo `30/12/2026`, 3 lượt luân phiên xuôi–ngược, nhiệt độ CPU `39.92°C → 44.30°C`).

**Giải thích ngắn:**
- **Lượng tử hóa `Q8_0 (W8A32, block_size=16)`:** là nén trọng số `int8` kèm `scale FP32` theo khối và giải lượng tử sang `FP32` lúc suy luận (không phải `W8A8` số nguyên); do đó mang lại lợi ích **giảm 65.3% dung lượng tệp ONNX** (`2.88×`) mà không tuyên bố giảm RAM hay tăng tốc `2.88×`.
- **Hiệu quả thực của `EE S2` & phân rã CPU đo trực tiếp trên Pi 4 (`rpi4_stage_profile_exp13.json`):** trên `Exp 1.3`, `EE S2` bỏ qua thực sự `76.70%` số hàng Decoder (`45,401 / 194,883` gói chạy Decoder), cắt riêng thời gian **Decoder giảm `72.59%`** (`0.923s → 0.253s`, nhanh hơn **`3.65×`**), cắt tổng **3 mạng ONNX giảm `33.44%`** (`1.998s → 1.330s`, nhanh hơn **`1.50×`**) và giảm `17.70%` thời gian AT (`2.062s → 1.697s`). Thời gian toàn pipeline giảm `5.17%–5.41%` vì đọc PCAP (`24.35%`) và trích 48 đặc trưng bằng Python (`47.07%`) chiếm `71.42%` tổng CPU trên Pi 4. Trên `Exp 1.1b` (thuần lành), tỷ lệ bỏ qua Decoder chỉ `0.06%` nên thời gian tương đương (`1.702s` vs `1.698s`).
- **Năng lượng tiêu thụ đo trực tiếp trên Pi 4 (P2.7, KOWSI USB-C meter):** khi Pi rảnh `P_idle = 3.0–3.4 W`; khi chạy tải ổn định `779,532` gói trong `72.11s` (`10,810.0 pkt/s`, `38.46°C → 43.82°C`), đồng hồ đo **`5.363 V × 0.848 A = 4.549 W`** (`75 mWh` tích lũy trong `63s`), tương ứng **`0.4208 mJ/gói`** toàn bo mạch và **`0.1063–0.1433 mJ/gói`** (trung bình `0.1248 mJ/gói`) cho phần công suất tăng thêm của IDS (`ΔP = 1.15–1.55 W`).
- **Khớp chéo kiến trúc & ổn định:** toàn bộ `207,895` gói (`Exp 1.1b + Exp 1.3`) × 4 cấu hình khớp **`0` sai khác nhãn** (`max |Δscore| ≤ 4.37e-6`) giữa Pi 4 ARM64 và PC x86_64; kiểm thử pause/resume checkpoint `10,000` gói trên Pi 4 khớp bit-exact (`max_diff = 0.0`).

---

## Mục 4. Còn hạn chế gì?

**Kết luận:** Phiên bản **Dual V5.3.1** đã giải quyết triệt để vấn đề rule phát hiện tấn công, rule chọn gói AT và đã hoàn tất toàn bộ các phép đo thực tế trên Pi 4 (tốc độ, phân rã CPU, năng lượng J/gói, tập mù 24h `P2.6`, và phiên live 31.1 phút có flood `P2.8`), không còn mục `CHƯA ĐO`. Tuy nhiên, vẫn còn **5 phát hiện vận hành và giới hạn thuật toán** cần công khai trung thực.

### Bảng 4. Tổng hợp 5 hạn chế còn tồn tại của Dual V5.3.1

| Hạn chế / Phát hiện thực nghiệm | Trạng thái | Số liệu đo thực tế / Phạm vi ảnh hưởng |
| --- | --- | --- |
| Lưu ý thu mẫu tập mù 24 giờ (P2.6) | ĐÃ ĐO (1 lượt duy nhất) | 26 PCAP khóa SHA-256 (1,628,028 gói, 0 loopback, 50/50 luồng kiểm toán PASS): MCC=0.9651, Macro-recall=100.00% (8/8 tấn công, 0 FN), FPR=1.06% (24h lành FPR=1.01%, theo giờ 0.06%–2.20%). Công khai minh bạch: PC phát cảm biến bị sleep 45.2 phút (07:53:37–08:38:50 ngày 29/12, ~23.25h MQTT hoạt động + reconnect 12 client; FPR hai giờ này vẫn chỉ 1.79% và 1.71%). |
| Rơi gói kernel & lỗi queue.Empty ở live flood (P2.8) | ĐÃ ĐO (31.1 phút live) | Phiên live 1,868.9s trên Pi 4 (4 đợt flood gồm publish_flood 164,950 & udp_flood 306,100): MCC=0.9601, Macro-recall=98.95%, FPR=5.61%, độ trễ 0.13s–1.23s, 0 queue drops (max depth 24,874), 0/447,033 lệch live vs offline. Tuy nhiên: (1) dưới đỉnh UDP flood >10,000 pkt/s đồng thời ghi PCAP qua tee, tcpdump rơi 18,270/465,319 gói ở kernel (3.93%); (2) FPR gói lành trong lúc flood tăng cục bộ 71.75% vs 0.88% lúc yên tĩnh; (3) ids.py --stdin-pcap bản khóa V5.3.1 văng _queue.Empty khi lặng >1s nên phải chạy qua wrapper bọc nguyên engine đóng băng. |
| Khởi động đúng lúc đang bị tấn công (Attack-at-start) | Hạn chế thuật toán đã đo | Do cửa sổ đầu W0 dùng trọng số đồng đều: khi khởi động lại tại cửa sổ tấn công ≥50% (V5.1.1), FPR tăng 99.97%–100% trên 4 tập dev và Recall giảm còn 56.8%–87.0%. Cần khởi động trong pha bình thường. |
| Chuyển nhiều miền đột ngột không reset | Hạn chế thuật toán đã đo | Khi chạy liên tiếp 5 miền không reset (V5.1.1), AT khóa học để chống đầu độc nên FPR = 100% ở 4 miền sau (Recall 99.99%). Mở khóa tự động (P3a/P3c) kéo FPR thuần lành xuống 2.62% nhưng làm tấn công kéo dài đầu độc AT (Exp 1.3 Recall tụt còn 39.05%). Khi di dời sang mạng mới cần reset AT. |
| Tấn công sai cú pháp MQTT & đặc trưng thủ công | Đánh đổi sau bỏ rule | Do loại bỏ parser MQTT và cờ lỗi cú pháp, chỉ dùng 48 đặc trưng thống kê L2–L4, kịch bản mqtt_malformed_fuzz trên Exp 1.2b còn sót 6,554/11,517 gói (Recall 43.09%; trên P2.6 và P2.8 đạt 100.00% và 98.14%). Ngoài ra, ở EE S2, luồng thoát sớm nhận trọng số cập nhật Rec-AT = 0 (lệch 1/2,863,502 gói so với EE OFF). |

**Giải thích ngắn:** Hai mục đầu công khai trung thực điều kiện thu mẫu `P2.6` (khoảng PC sleep `45.2 phút`) và phát hiện vận hành thật khi stress live `P2.8` (`3.93%` rơi ở nhân dưới đỉnh `>10k pkt/s` UDP flood + `queue.Empty` ở `ids.py --stdin-pcap` khi lặng `>1s`, cần vá 3 dòng ở bản bảo trì). Ba mục sau (`khởi động giữa tấn công`, `chuyển nhiều miền đột ngột không reset`, `sót mqtt_malformed_fuzz trên Exp 1.2b`) là giới hạn bản chất của mô hình không giám sát, không dùng luật giao thức.

---

## Phụ lục A — Kiểm kê điều kiện viết tay (Việc 1 tại `6f249cc`) và xử lý ở Dual V5.3.1

| Tệp và dòng (bản cũ 6f249cc) | Điều kiện viết tay cũ | Ngưỡng / giá trị cũ | Trạng thái ở Dual V5.3.1 |
| --- | --- | --- | --- |
| drift/target_reference.py 153–180 | Cổng chọn gói MQTT _collect_members (handshake / midstream / QoS0 / risk / tốc độ) | msg≥3/10, ≤20 tin/s, wildcard=0, closed thiếu DISCONNECT | ĐÃ XÓA BỎ HOÀN TOÀN |
| protocol/behavior.py 137–190 | Đánh dấu rủi ro nhóm _unclean và chặn core_allowed | đóng ≤5.0888s, ≥3 phiên/30s, giữ risk 30s | ĐÃ XÓA BỎ HOÀN TOÀN |
| protocol/mqtt_session.py 173–396 | Phân tích trạng thái phiên MQTT và cờ lỗi cú pháp | mqtt_valid / incomplete_mqtt / mqtt.invalid_header | ĐÃ XÓA BỎ HOÀN TOÀN |
| io/session_stream.py 157–201; drift/routed.py 71–139 | session_evidence và preserve_unverified_source_alerts | nhánh unverified_source_union, ngân sách đuôi 3×(1−q) | ĐÃ XÓA BỎ HOÀN TOÀN |
| drift/target_reference.py 95–151, 226–263 | Thu mẫu, fit 3/6 khối, kiểm định khối sau, chống co/giãn ngưỡng | source_alarm_mass≥0.5, min_actors=3, refresh=32, outside≤0.10 | ĐÃ THAY BẰNG F3 KISH-HOTELLING (0 luật chọn mẫu) |
| early_exit/diversity.py; drift/media_target.py | Cổng giao thức DiversityExit (HTTP/RTP/QUIC/DTLS) và MediaTarget | HTTP≥128, RTP≥99%, PAT/PMT≥2, PES≥32 | ĐÃ XÓA BỎ HOÀN TOÀN |
| early_exit/conformal_eefp.py 375–421 | Thoát sớm có giám sát EEFP Exit-1 & Exit-2 | p-value vs α, u vs (tau_low, tau_high) theo ε | ĐÃ THAY BẰNG EE S2 KHÔNG GIÁM SÁT (chặn dưới toán học) |

- Chi tiết đầy đủ 18 nhóm điều kiện của bản cũ: `outputs/review_lan_3_ablation/VIEC1_HANDCRAFTED_CONDITIONS.md`.
- 12 tệp dự đoán `.csv.gz` (Việc 2): `outputs/review_lan_3_ablation/predictions_gz/{t4_blind_8h,exp_1_3}_{A..F}_predictions.csv.gz`.

## Phụ lục B — Đối chiếu bản cũ có rule (`6f249cc`) và các cấu hình lượng tử hóa / EE

| Phiên bản / Cấu hình | Trạng thái rule | FP | FN | MCC | F1 | FPR | Đạt <10% | Dung lượng ONNX |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V8.5.3 FP32 (6f249cc — bản cũ, t4_blind_8h) | Bỏ rule báo động, CÒN rule chọn gói AT | 8,532* | 43,106* | 0.9172* | 96.21%* | 1.58%* | chỉ đo t4* | 182.33 KiB |
| Dual V5.3.1 FP32 — EE OFF (8 tập) | Không rule báo động/AT/MQTT | 41,086 | 16,624 | 0.95959 | 98.1313% | 3.0854% | 8/8 | 147.87 KiB |
| Dual V5.3.1 FP32 — EE S2 (8 tập) | Không rule báo động/AT/MQTT | 41,068 | 16,640 | 0.95959 | 98.1313% | 3.0840% | 8/8 | 147.87 KiB |
| Dual V5.3.1 Q8_0 (W8A32) — EE OFF (8 tập) | Không rule báo động/AT/MQTT | 40,446 | 17,049 | 0.95973 | 98.1376% | 3.0373% | 8/8 | 51.29 KiB (2.88×) |
| Dual V5.3.1 Q8_0 (W8A32) — EE S2 [Chính thức] | Không rule báo động/AT/MQTT | 40,447 | 17,049 | 0.95973 | 98.1376% | 3.0374% | 8/8 | 51.29 KiB (2.88×) |
| Dual V5.3 W8A8 Dynamic [Đối chứng lượng tử] | Không rule báo động/AT/MQTT | 48,277 | 12,801 | 0.95735 | 98.0293% | 3.6254% | 7/8 (rớt) | — |

*Ghi chú:* Dòng đầu là **bản cũ (`6f249cc`, đã bỏ rule báo động, còn rule chọn gói cho AT)**, chỉ dùng để đối chứng lịch sử trên `t4_blind_8h` (`no_ee`). Đối chứng `W8A8 Dynamic` làm tăng `+7,191` FP và rớt xuống `7/8` tập `<10%`, khẳng định lựa chọn `Q8_0 (W8A32)` là cần thiết.

## Phụ lục C — Chuỗi khóa toàn vẹn SHA-256 & đường dẫn biên nhận

| Hạng mục khóa toàn vẹn (Dual V5.3.1) | Giá trị / SHA-256 |
| --- | --- |
| Gói triển khai Raspberry Pi 4 (273,891 B, 27 tệp) | 3cc1814bdb6759661bad12f7a433de8b31bf6278c6cf450733550399cc58adc8 |
| RELEASE_LOCK.json (26 tệp mã & artifact) | f031d868d84fa0aa9ce3f79d9d373d524ecdb1eac7451996feba00a30d93a831 |
| DUAL_V531_MANIFEST.json | 826257adf768af1ef5bfc0193c72662a20778e1019c320e9d02a1bb5b6f5ba84 |
| PREDICTIONS_LOCK.json V5.3 (48 tệp NPZ, 8 tập) | bc6e66f19bf28c2548fe3016fbebdd03ef997cab7a7ddfa4b767dba7de921839 |
| PREDICTIONS_LOCK.json V5.0.1 Clean (AT nền đóng băng) | 4c7fba68b1cab519cda002a1990a9ffc98957f2aca7c3a059126b9d7330f724b |
| Kiểm tra trên Pi 4 (verify_package.py + Checkpoint + Parity) | PASS: 26/26 hash, AST=0, 0 lịch refresh, 0/207,895 lệch nhãn ARM64 vs PC |
| Đo năng lượng Pi 4 (KOWSI USB-C meter + ảnh bằng chứng) | rpi4_energy_measurement.json; photo SHA-256: 269c433e5050889d037c3fba... |
| Phân rã CPU từng tầng trên Pi 4 (Exp 1.3) | rpi4_stage_profile_exp13.json (3 mạng ONNX -33.44%, Decoder -72.59%, Python IO+Feat 71.4%) |
| Tập mù 24h P2.6 LOCK.json & predictions.npz (1,628,028 gói) | LOCK: 8ada14b21b3da0a82629df9c...; PRED: f1bbe7453fd4910040775979... |
| Phiên live 31 phút P2.8 PCAP & phân tích (447,033 gói) | PCAP: 1ddd087bb1b19abeb4a1c5fa...; 0/447,033 lệch live vs offline |
| 12 tệp predictions.csv.gz (Việc 2, bản cũ 6f249cc) | outputs/review_lan_3_ablation/predictions_gz/ (t4 & exp_1_3 A–F, đã đối chiếu SHA-256) |

**Đường dẫn thư mục chính trên máy:**
- Báo cáo & số liệu tổng hợp lần 3: `D:/DATN(1)/DATN/ĐATN/V8_1_edge_int8/outputs/bao_cao_tra_loi_nhan_xet_lan3_20261230/`
- Bản triển khai chính thức RPi4 (`Dual V5.3.1`): `D:/DATN(1)/DATN/ĐATN/V8_1_edge_int8/outputs/dual_v531_deploy_clean_20261230_1938/`
- Kiểm chứng 8 tập lượng tử hóa (`Dual V5.3`): `D:/DATN(1)/DATN/ĐATN/V8_1_edge_int8/outputs/dual_v53_q80_20261230_1922/`
- Kiểm toán độc lập Codex V5.3: `D:/DATN(1)/DATN/ĐATN/V8_1_edge_int8/outputs/audit_v53_codex_pc01/`
- Nghiên cứu ổn định–dẻo dai AT (`V5.1 / V5.1.1 / V5.1.2`): `outputs/dual_v511_20261230_1805/` & `outputs/dual_v512_p3c_rebaseline_20261230_1823/`
