# Dual V5.3.1 Deployment Clean (Raspberry Pi 4 / Linux & Windows)

- **Scope:** Edge-only, Rule-free, Unsupervised Online Domain Adaptation (frozen GAN-VAE, frozen Dual V5.0.1 Clean AT, zero refresh schedules, zero protocol rules, zero supervised EEFP).
- **Quantization:** `Q8_0 (W8A32, block_size=16)` — 8-bit weight compression (`151,415 B -> 52,518 B`, `2.88x`) with FP32 runtime dequantization (NOT `W8A8` integer execution).
- **Modes (deployment-only):**
  - `kish-dual-joint`: EE OFF (100% Encoder Tail + 100% Decoder).
  - `kish-dual-ee-s2` (default): Stage-2 mathematical lower-bound Decoder skip (`51.23%` Decoder skipped across 8 datasets; `2,863,501/2,863,502` agreement with `Q8_0 Joint`).
- **Install runtime dependencies:** `pip install -r requirements_rpi4.txt` (includes required `threadpoolctl`; `psutil` is optional fallback for memory probes).
- **Verify (from repo root):** `python -B -X utf8 dual_v531/verify_package.py`
- **Verify (inside `dual_v531/`):** `python3 -B -X utf8 verify_package.py`
- **Benchmark:** `python3 -B -X utf8 bench_rpi4.py --pcap <file.pcap> --rounds 3 --out bench_out`
- **Full-source handoff (48-feature training, calibration, Q8_0 export, historical eval):** see [research/README.md](research/README.md).

## Bàn giao mã nguồn

Tải toàn bộ kho để chạy các ví dụ dùng dữ liệu kèm theo. Chỉ cần thư mục này nếu chạy mô hình đã huấn luyện trên PCAP riêng. Sau khi cài các thư viện ở trên, chạy từ thư mục `dual_v531` và chọn thư mục kết quả chưa tồn tại.

```bash
python -B -X utf8 ids.py --pcap ../datasets/exp_1_3/exp_1_3_wlan0.pcap --out ../outputs/v531_demo
```

Mã [huấn luyện GAN-VAE](research/train_ganvae48.py), [hiệu chuẩn Dual AT](research/fit_calibrate.py), [lượng tử hóa](research/quantize_q8_0.py) và [đánh giá](research/eval_historical.py) nằm trong [research](research/README.md). Khóa RELEASE_LOCK.json kiểm tra gói triển khai. Bộ kiểm tra nghiên cứu chạy riêng.
