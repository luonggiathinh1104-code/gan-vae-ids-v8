# Dual V5.3.1 — Bộ mã nguồn nghiên cứu đầy đủ (`dual_v531/research/`)

Gói này chuyển thể độc lập, di động (chỉ dùng đường dẫn tương đối trong repo, không phụ thuộc thư mục nghiên cứu ngoài) toàn bộ chuỗi tạo nên **Dual V5.3.1 Deployment Clean**: tiền xử lý 48 đặc trưng tách luồng, huấn luyện **GAN-VAE + Discriminator** và xuất ONNX, khớp tham chiếu **Dual AT** & hiệu chuẩn ngưỡng `tau_kjoint`, lượng tử hóa **`Q8_0 (W8A32, block_size=16)`**, và đánh giá đối chứng lịch sử có khóa mã băm trước khi đọc nhãn.

## 1. Phạm vi & Tách biệt với bản cũ 71 đặc trưng

- **Dual V5.3.1 (`dual_v531/research/` + `dual_v531/`):** **48 đặc trưng thống kê tầng L2–L4** tách luồng (`parse_packet_v45`, `window_features_v45_local`), **Edge-only**, **không dùng luật phát hiện tấn công**, không phân tích MQTT/cổng dịch vụ, không dùng đầu thoát sớm có giám sát (`EEFP`). Khi suy luận mỗi luồng độc lập: reset về cùng trạng thái Edge, chấm điểm nhân quả trước rồi mới cập nhật trạng thái sạch; chỉ dùng nhãn **sau** khi đã khóa SHA-256 dự đoán (`PREDICTIONS_LOCK.json`).
- **Bản cũ 71 đặc trưng (`training/train_base_ganvae.py` + `V8_1_edge_int8/`):** là pipeline lịch sử tách biệt hoàn toàn (VAE 71 đặc trưng, Mahalanobis/kNN, `EEFP`), được **giữ nguyên** chỉ để đối chiếu lịch sử và **không** được dùng để huấn luyện hay xuất trọng số Dual V5.3.1.

## 2. Chứng minh nguồn gốc trọng số (`PROVENANCE.json`)

Toàn bộ tệp trong `dual_v531/artifacts/` trùng khớp SHA-256 với chuỗi đóng băng sau:

| Thành phần trong `dual_v531/artifacts/` | Nguồn gốc | SHA-256 |
| :--- | :--- | :--- |
| `fp32/enc_stage1_exit1.onnx` | `dual_v43` (`seed=104`, `best_epoch=30/40`) | `09ee5cb4...d979` |
| `fp32/enc_tail.onnx` | `dual_v43` | `c68f77a5...4949` |
| `fp32/decoder_fp32.onnx` | `dual_v43` | `dd186716...ab57` |
| `source_normalizer_v50.npz` | `dual_v43` + `var_edge_loc` (`dual_v45a`, `shrink=0.90`) | `acc3ec47...7cf8` |
| `sim_metric_v50.npz` | `dual_v48` (`sigma_flow=1.2`, `alpha_emb=0.10`) | `1cdf6da2...038c` |
| `f3_rec_at_1d_ref_v50.npz` | `dual_v48` (`n_fit=15,224`, `eps_rec=1e-8`) | `8adbcede...10f8` |
| `f3_flow48_edge_ref_v52.npz` | `dual_v501_clean` / `dual_v521_ee` (`n_fit=936`, `ef=0.10`) | `58ed6626...3686` |
| `f3_flow_rec_edge_ref_v52.npz` | `dual_v501_clean` / `dual_v521_ee` (`n_fit=936`) | `e59fe3de...6ccb` |
| `q8_0_w8a32/*.onnx` (`52,518 B`) | `dual_v53_q80` (`Q8_0 W8A32, block_size=16`, giải lượng tử về FP32) | Xem `PROVENANCE.json` |
| `DUAL_V531_MANIFEST.json` | `dual_v531` (`tau_kjoint=7.843106499064831`) | `826257ad...ba84` |

*(Mã băm đầy đủ và SHA-256 của 10 tệp `Edge-IIoTset` gốc nằm trong [`PROVENANCE.json`](PROVENANCE.json).)*

## 3. Dữ liệu đầu vào

- **Chạy kiểm chứng & thử nghiệm trong repo (`--slice-mode bundled` / `smoke`):** dùng trực tiếp 10 lát benign có sẵn tại `datasets/train_benign_edge/` (`5,000` gói/tệp, đã xác minh `0%` trùng gói với `datasets/eval_4ds/edge/`).
- **Tái huấn luyện đúng giao thức gốc (`--slice-mode full`):** cần cung cấp thư mục ngoài chứa đủ 10 tệp PCAP benign đầy đủ của `Edge-IIoTset` (`>= 124,000` gói/tệp, đúng tên & SHA-256 trong `PROVENANCE.json` -> `external_full_edge_inputs`):
  - `eval_excluded`: `[0, 10000)`
  - `train`: `[10000, 34000)` (`240,000` gói)
  - `dev`: `[34000, 38000)` (`40,000` gói)
  - `h6`: `[70000, 72000)` (`20,000` gói, chia thời gian 70/30 `fit`/`cal`)
  - `n0`: `[76000, 96000)` (`200,000` gói, chia cân bằng 70/30 `N0_fit`/`N0_dev`)
  - `n2`: `[112000, 124000)` (`120,000` gói, chia cân bằng 60/40 `N2_cal`/`N2_holdout`)

## 4. Các lệnh chạy chính (từ thư mục gốc repo)

### Kiểm tra nhanh trên PC

Dùng bản clone đầy đủ có `datasets/` và `T2_mqtt_testbed/`. Chạy từ gốc kho trong môi trường Python 3.9 x64 riêng. File requirements bên dưới ghi các phiên bản dùng khi thử trên PC. Raspberry Pi chạy suy luận chỉ cần [các thư viện runtime](../requirements_rpi4.txt).

Bài thử huấn luyện sáu epoch trên một phần dữ liệu, kiểm tra ONNX và chạy mô hình vừa tạo. Phần đối chứng lịch sử sau đó sử dụng trọng số phát hành. Mỗi lần chạy cần đường dẫn đầu ra mới.

```bash
python -m pip install -r dual_v531/research/requirements.txt
python -B -X utf8 dual_v531/verify_package.py
python -B -X utf8 dual_v531/research/verify_handoff.py --out outputs/hand531_test
```

### Huấn luyện và hiệu chuẩn

Ví dụ dưới đây dùng dữ liệu rút gọn trong kho. Để dùng dữ liệu đầy đủ, thay lệnh bước 1 bằng lệnh sau và chỉ tới thư mục có 10 PCAP gốc được liệt kê trong [PROVENANCE.json](PROVENANCE.json). Chọn một trong hai cách chuẩn bị trước khi chạy các bước 2–4.

```bash
python -B -X utf8 dual_v531/research/prepare_edge.py --edge-dir "/path/to/Edge-PCAP" --slice-mode full --verify-full-hashes --out outputs/v531_src/prepare
```

Các lệnh nhiều dòng dùng cú pháp Bash. Trong PowerShell, gộp các dòng và bỏ dấu gạch chéo ngược cuối dòng.

```bash
# 1. Tiền xử lý & tách lát Edge (dùng --slice-mode full --verify-full-hashes với dữ liệu gốc đầy đủ)
python -B -X utf8 dual_v531/research/prepare_edge.py \
  --edge-dir datasets/train_benign_edge --slice-mode bundled --out outputs/v531_src/prepare

# 2. Huấn luyện GAN-VAE 48D + Discriminator + Exit-1 ridge + xuất 4 ONNX FP32 + SimilarityMetricV50
python -B -X utf8 dual_v531/research/train_ganvae48.py \
  --prepare-dir outputs/v531_src/prepare --out outputs/v531_src/train --seed 104

# 3. Khớp tham chiếu Dual AT (N0_fit tạm, N0_dev chọn eig_floor_flow, N2_cal hiệu chuẩn tau_kjoint một lần)
python -B -X utf8 dual_v531/research/fit_calibrate.py \
  --prepare-dir outputs/v531_src/prepare --train-dir outputs/v531_src/train --out outputs/v531_src/fit

# 4. Lượng tử hóa Q8_0 (W8A32, block_size=16) & tạo DUAL_V531_MANIFEST.json
python -B -X utf8 dual_v531/research/quantize_q8_0.py \
  --fit-dir outputs/v531_src/fit --out outputs/v531_src/quant \
  --holdout-npz outputs/v531_src/prepare/edge_slices/N2_holdout_v531.npz
```

Để thử trực tiếp mô hình vừa tạo, dùng lệnh sau.

```bash
python -B -X utf8 dual_v531/ids.py --artifacts-dir outputs/v531_src/quant/artifacts --pcap datasets/exp_1_3/exp_1_3_wlan0.pcap --out outputs/v531_src/demo
```

Lệnh đánh giá bên dưới dùng trọng số đã phát hành. Để đánh giá mô hình vừa tạo, đổi `--artifacts-dir` thành `outputs/v531_src/quant/artifacts` và chọn đường dẫn `--out` khác. Các tập Edge, MQTTset và GothX sử dụng nhãn theo pha thu. Trình đánh giá đọc kế hoạch chứa siêu dữ liệu để lấy thứ tự và hash PCAP trước khi dự đoán, chỉ dựng vector nhãn và tính chỉ số sau khi khóa dự đoán.

### Đánh giá đối chứng lịch sử (khóa SHA-256 dự đoán trước nhãn, hỗ trợ so sánh AT OFF/ON với EE OFF)
```bash
python -B -X utf8 dual_v531/research/eval_historical.py \
  --artifacts-dir dual_v531/artifacts --precision q8_0_w8a32 \
  --modes kish-dual-ee-s2 kish-dual-joint --include-at-off \
  --datasets exp_1_1b exp_1_2b exp_1_3 mqtt_ids2020_260k gothx_v1 mqttset edge t4_blind_8h \
  --out outputs/v531_hist_eval
```

## 5. Giới hạn minh bạch

- **Tương đương trọng số:** Chạy lại ở chế độ `smoke` hoặc `bundled` (chỉ 5,000 gói/tệp) chỉ kiểm chứng tính đúng đắn cơ học của mã nguồn từ đầu đến cuối; **không** tuyên bố tương đương với trọng số đóng băng `dual_v531/artifacts/` nếu chưa chạy đủ `--slice-mode full` trên 10 PCAP đầy đủ và kiểm tra khớp chỉ số.
- **Lượng tử hóa `Q8_0 W8A32`:** là nén trọng số 8-bit theo khối (`block_size=16`, lưu hệ số `scale` FP32) và giải lượng tử sang FP32 khi suy luận — **không phải** suy luận số nguyên `W8A8`.
- **Phạm vi dữ liệu đánh giá:** 8 tập PCAP trong repo (`edge`, `mqttset`, `mqtt_ids2020_260k`, `gothx_v1`, `exp_1_1b`, `exp_1_2b`, `exp_1_3`, `t4_blind_8h`) là **tập đối chứng lịch sử** đã dùng trong phát triển; không gọi là đánh giá mù độc lập.
- **Phụ thuộc `threadpoolctl` & `psutil`:** `dual_v531/requirements_rpi4.txt` đã khai báo `threadpoolctl` (bắt buộc) và `psutil` (tùy chọn dự phòng đo bộ nhớ).
