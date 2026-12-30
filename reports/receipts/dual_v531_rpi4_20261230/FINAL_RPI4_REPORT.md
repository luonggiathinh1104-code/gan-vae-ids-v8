# Báo cáo Triển khai & Benchmark Phần cứng Thực tế trên Raspberry Pi 4 — Dual V5.3.1 Deployment Clean

- **Gói triển khai:** `D:\DATN(1)\DATN\ĐATN\V8_1_edge_int8\outputs\dual_v531_deploy_clean_20261230_1938\release\DUAL_V531_RPI4_CLEAN.zip` (`273,891` B, SHA-256 = `3cc1814bdb6759661bad12f7a433de8b31bf6278c6cf450733550399cc58adc8`).
- **Phần cứng đo thực tế (`admin@Ras4`):** `Linux-6.18.50+rpt-rpi-v8-aarch64-with-glibc2.41` (4× ARM Cortex-A72, 3,794 MiB RAM), Python `3.13.5`, NumPy `2.1.3`, SciPy `1.15.3`, ONNX Runtime `1.20.1`, `--ort-threads 1` (`ORT/BLAS=1`).
- **Kiểm chứng trên Pi 4 (`verify_package.py`):** `passed=True`, `26/26` tệp khớp SHA-256, AST `0` vi phạm, `0` lịch refresh, nguồn đo đỉnh RAM = **`linux_proc_VmHWM`** (`VmHWM`, đối chiếu `ru_maxrss = 97.273 MiB`).
- **Nhiệt độ CPU Pi 4:** trước chạy `39.92°C` → sau 24 lượt benchmark liên tiếp `44.30°C` (không quá nhiệt / không giảm xung).
- **Pause/Resume Checkpoint trên ARM64 (`exp_1_3`, 10,000 gói, dừng tại 5,000):** `BIT-EXACT PASS` (`max_diff = 0.0`).
- **Lưu ý phạm vi:** Chưa truy cập tập mù 24h; toàn bộ phép đo thực hiện trên 2 PCAP lịch sử (`exp_1_1b` và `exp_1_3`).

## 1. Benchmark Ghép Cặp Luân Phiên Trên Raspberry Pi 4 (`3` lượt, `ORT/BLAS=1`)

### 1.1. `exp_1_3` (`194,883` gói hỗn hợp tấn công + bình thường)
| Precision & Mode | Wall trung vị (s) | Min–Max (s) | Throughput (pkt/s) | Peak RSS `VmHWM` (MiB) | Decoder Skip | Alerts |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| `fp32__kish-dual-joint` | **18.5995s** | 18.490–18.638s | 10,477.9 | 117.043 MiB | 0.00% | 173,152 |
| `fp32__kish-dual-ee-s2` | **17.5844s** | 17.486–17.600s | 11,082.8 | 116.992 MiB | 76.41% | 173,134 |
| `q8_0_w8a32__kish-dual-joint` | **18.5374s** | 18.494–18.552s | 10,513.0 | 117.309 MiB | 0.00% | 173,222 |
| `q8_0_w8a32__kish-dual-ee-s2` | **17.5789s** | 17.486–17.585s | 11,086.2 | 117.078 MiB | 76.70% | 173,222 |

- Giảm thời gian chạy ghép cặp trên `exp_1_3` (Pi 4): **`q8_0 EE S2` vs `q8_0 Joint` = `5.17%`** (`18.537s → 17.579s`); **`fp32 EE S2` vs `fp32 Joint` = `5.46%`**; **`q8_0 EE S2` vs `fp32 Joint` = `5.49%`**.

### 1.2. `exp_1_1b` (`13,012` gói thuần bình thường)
| Precision & Mode | Wall trung vị (s) | Min–Max (s) | Throughput (pkt/s) | Peak RSS `VmHWM` (MiB) | Decoder Skip | Alerts |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| `fp32__kish-dual-joint` | **1.6985s** | 1.690–1.774s | 7,660.9 | 98.855 MiB | 0.00% | 328 |
| `fp32__kish-dual-ee-s2` | **1.7025s** | 1.702–1.705s | 7,643.1 | 98.887 MiB | 0.06% | 328 |
| `q8_0_w8a32__kish-dual-joint` | **1.6978s** | 1.697–1.704s | 7,664.2 | 99.035 MiB | 0.00% | 335 |
| `q8_0_w8a32__kish-dual-ee-s2` | **1.7024s** | 1.699–1.711s | 7,643.2 | 99.043 MiB | 0.06% | 335 |

## 2. Đối Chiếu Khớp Dự Đoán Giữa Raspberry Pi 4 (`aarch64`) và PC (`x86_64` V5.3 Đã Khóa)
| Dataset & Cấu hình | Tổng gói | Sai khác `pred` | Sai khác `exit_code` | `max |Δscore|` |
| :--- | ---: | ---: | ---: | ---: |
| `exp_1_1b__fp32__kish-dual-joint` | 13,012 | 0 | 0 | 4.367e-06 |
| `exp_1_1b__fp32__kish-dual-ee-s2` | 13,012 | 0 | 0 | 4.367e-06 |
| `exp_1_1b__q8_0_w8a32__kish-dual-joint` | 13,012 | 0 | 0 | 3.405e-06 |
| `exp_1_1b__q8_0_w8a32__kish-dual-ee-s2` | 13,012 | 0 | 0 | 3.405e-06 |
| `exp_1_3__fp32__kish-dual-joint` | 194,883 | 0 | 0 | 4.003e-06 |
| `exp_1_3__fp32__kish-dual-ee-s2` | 194,883 | 0 | 0 | 3.970e-06 |
| `exp_1_3__q8_0_w8a32__kish-dual-joint` | 194,883 | 0 | 0 | 2.823e-06 |
| `exp_1_3__q8_0_w8a32__kish-dual-ee-s2` | 194,883 | 0 | 0 | 2.847e-06 |
