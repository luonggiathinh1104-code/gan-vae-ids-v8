# V8.1 Edge (`Q8_0` W8A32 / M-QAT-KD, Torch-Free ONNX Runtime) cho Raspberry Pi 4 (4GB)

Ngày cập nhật: **15/12/2026** *(bổ sung đối chứng `FP32 vs Q8_0` cùng phiên bản code, khảo sát đánh đổi độ trễ cửa sổ `--realtime-profile`, và chuẩn hóa toàn bộ thuật ngữ thực nghiệm)*.  
Thư mục độc lập: `V8_1_edge_int8/` — **không chỉnh sửa bất kỳ file hay hash đã khóa nào** của `V8_eefp/` (V8.1 PyTorch FP32 gốc), `V7_early_exit/`, `V6_drift/`, `V5_baseline/`.

> **[THÔNG BÁO THU HỒI SỐ LIỆU NGÀY 04/12/2026 (`610.4s`)]**  
> Bảng số liệu `Q8_0` ngày `04/12/2026` (tổng thời gian `610.4s`, `mqtt_ids2020_260k F1=93.137% / FPR=11.716%`, `mqttset F1=98.044% / FPR=1.697%`) thuộc phiên bản **trước 4 cải thiện độ ổn định ngày 07/12/2026**, nay **chính thức thu hồi và không còn sử dụng**.  
> Bộ số liệu chính thức duy nhất cho phiên bản code hiện hành nằm ở **Mục 3.2, 3.3 và 3.4** dưới đây (`benchmark_4ds_int8_ptq_mixed/` và `benchmark_4ds_fp32/`).

---

## 1. Kiến trúc hệ thống, Ranh giới Giám sát & Bài toán Lượng tử hóa

Hệ thống V8.1 (`V8.1-R746-EEFP-Combo123`) gồm **5 mạng neural** với tổng cộng **45.818 tham số hoạt động** (đã loại bỏ nhánh `logvar` 3.120 tham số không dùng khi suy luận):
1. `vae_encoder` (ghép `encoder + mu`): `71 → 128 → 64 → 48` (20.592 tham số, `81.35 KB` ONNX FP32)
2. `vae_decoder`: `48 → 64 → 128 → 71` (20.615 tham số, `81.18 KB` ONNX FP32)
3. `diversity_head`: `50 → 32 → 1` (1.665 tham số, `6.94 KB` ONNX FP32)
4. `eefp_exit1`: `38 → 32 → 1` (1.281 tham số, `5.68 KB` ONNX FP32)
5. `eefp_exit2`: `50 → 32 → 1` (1.665 tham số, `7.18 KB` ONNX FP32)

### Ranh giới giám sát của mô hình
* **GAN-VAE nền + Bộ thích nghi miền AT (`TargetReference`, `MediaTarget`):** Học hoàn toàn **không giám sát (benign-only)**, chỉ sử dụng lưu lượng bình thường miền nguồn `Edge` để train và cập nhật tham chiếu bằng mẫu giả bình thường không dùng nhãn lúc chạy.
* **Bộ dự đoán thoát sớm EEFP (`eefp_exit1`, `eefp_exit2`):** Huấn luyện **có giám sát (`compute_eefp_targets`)** trên tập dev tách biệt gói (`0%` trùng gói với tập test, `0` gói `GothX v1`) trong `V8_eefp/train_eefp.py`. Vì vậy không được gọi chung toàn pipeline có EEFP là "hoàn toàn không dùng nhãn tấn công".

### Vì sao PTQ INT8 kích hoạt (`W8A8`) gây bùng nổ FPR?
1. **Độ nhạy cực cao của kênh lỗi tái tạo (`rec`):** Mẫu số chuẩn hóa nguồn `divisors[0] = 0.001545` cực nhỏ; nhiễu lượng tử hóa chỉ `+0.0017` ở đầu ra `vae_decoder` đã cộng `+1.10` vào điểm bất thường và vượt ngưỡng `threshold = 1.0517`.
2. **Khuếch đại trị riêng Mahalanobis (`DiversityExit`):** Các ma trận nghịch đảo hiệp phương sai `precision` trong `DiversityExit` có trị riêng cực đại tới **`100.000,04`**; nhiễu lượng tử hóa $\Delta\mu$ ở đầu ra `vae_encoder` bị khuếch đại bậc hai $\Delta\mu^T P \Delta\mu$.

---

## 2. Giải pháp & Các cải thiện kỹ thuật (07/12 – 15/12/2026)

1. **Biến thể mặc định — Nén trọng số 8-bit theo khối `Q8_0` (`int8_ptq_mixed`, kiến trúc `W8A32`):**
   * Thay vì dùng thuật ngữ gây hiểu nhầm "tính toán 8-bit", `Q8_0` trong `quantize_q8_0.py` là **nén trọng số 8-bit theo khối (`W8A32`, `block_size=16`)**: lưu trọng số `int8` kèm `fp32` block scales và giải nén về `fp32` tại thời điểm chạy qua chuỗi node `Cast(int8→fp32) → Mul → Reshape` (`int8_w8a32_qat` dùng `DequantizeLinear`), **nhân ma trận vẫn thực hiện bằng `FP32`**.
   * Dung lượng 5 mạng ONNX giảm từ `182.33 KB` (`186.709 bytes`) xuống **`64.59 KB` (`66.143 bytes`, nén `2.82×`)**.
   * Biến thể nghiên cứu **`int8_w8a32_qat`** (`53.50 KB`, `54.780 bytes`, nén `3.41×`, M-QAT-KD) vẫn được giữ đầy đủ trong `runtime/models/int8_w8a32_qat/`.
2. **Tối ưu tốc độ Runtime & Cấu trúc `runtime/`:**
   * Reorganize mã nguồn vào `runtime/core/`, `runtime/io/`, `runtime/early_exit/`, `runtime/drift/`, `runtime/protocol/`.
   * Thay `dpkt` lặp lại bằng `fast_packet.py` (`struct` một lượt có `@lru_cache`), lọc sớm giao thức, vector hóa lười & batch `cKDTree` trong `SessionQuality`, bỏ tính trùng khi `_flush`, batch CSV I/O.
3. **Cải thiện độ ổn định thích nghi, telemetry và độ trễ cửa sổ:**
   * **Chống co hẹp tham chiếu sau tấn công (`TargetReference` & `MediaTarget`):** Lưu `anchor_state` thế hệ đầu tiên, đánh giá theo `min(old, anchor_state)` và siết `min_contraction=0.98`, `anchor_floor=0.95`.
   * **Telemetry `Warm-up` (`adaptation_state`):** Gắn nhãn `warming_up` khi đang thu thập tham chiếu mới; ghi `warmup_windows` / `warmup_alerts` vào `summary.json` và hiển thị `[WARMUP]` trên `live_ids.py`.
   * **Cấu hình giảm độ trễ phát hiện (`T9`):** Bổ sung `--max-packets [1..1000]`, `--adaptive-flush-seconds` và preset `--realtime-profile` (`max_packets=256, max_buffer_seconds=5.0, adaptive_flush_seconds=2.0`) vào `runtime/run.py` trong khi giữ nguyên mặc định (`1000 / 30s`) để bảo toàn parity tái lập offline.
   * **Hỗ trợ `online_ref_ok` ở `Exit 2`:** Tận dụng tham chiếu online đã học để `Exit 2` thoát sớm trên miền mới.

---

## 3. Kết quả kiểm chứng

### 3.1. Chọn biến thể lượng tử hóa trên Held-out Dev-Val (0% trùng test, 0% GothX v1)
Nguồn: `QUANTIZATION_EXPORT_REPORT.json` (`val_samples = 4.096`).

| Biến thể | Kích thước 5 mạng (Nén) | `rec/div0` MAE | `rec/div0` P99 | `maha_drift` Mean | `maha_drift` P99 | Kết luận Dev-Val |
|---|---:|---:|---:|---:|---:|---|
| `fp32` *(ONNX tham chiếu)* | 182.33 KB (`1.00×`) | 0.0000 | 0.0001 | 0.00 | 0.00 | Baseline |
| `int8_dynamic` *(PTQ W8A8)* | 65.44 KB (`2.79×`) | 0.2637 | 1.5136 | 2,715.36 | 7,661.44 | Nhiễu kích hoạt cao |
| `int8_static` *(PTQ W8A8)* | 72.76 KB (`2.51×`) | 0.3912 | 2.0471 | 5,022.52 | 9,522.38 | Nhiễu kích hoạt cao |
| `int8_static_mixed` | 97.72 KB (`1.87×`) | 0.2838 | 2.0530 | 5,022.52 | 9,522.38 | Nhiễu kích hoạt cao |
| `int8_w8a32_ptq` *(PTQ W8A32)* | 53.84 KB (`3.39×`) | 0.2133 | 0.9024 | 568.47 | 4,091.80 | Khá hơn W8A8 |
| **`int8_w8a32_qat` *(M-QAT-KD, W8A32)*** | **`53.50 KB` (`3.41×`)** | **0.0390** | **0.3828** | **254.10** | **1,833.86** | **Ít nhiễu nhất (QAT)** |
| `int8_w8a8_qat` *(QAT W8A8)* | 64.42 KB (`2.83×`) | 0.1031 | 2.2232 | 3,124.34 | 14,881.24 | Nhiễu kích hoạt cao |

---

### 3.2. Kiểm định 4 dataset chính thức (`1.243.801` gói): V8.1 `Q8_0` (`int8_ptq_mixed` W8A32) vs. V8.1 PyTorch FP32 gốc
Nguồn: `benchmark_4ds_int8_ptq_mixed/COMPARISON_INT8_VS_FP32_4DS.json`.  
*(Lưu ý phương pháp: 4 dataset này đã được dùng để đối chiếu sau các chỉnh sửa ngày 07/12, không phải kiểm định mù độc lập. Trong đó `gothx_v1` có 0 gói trong train nhưng từng dùng để đánh giá chọn nhánh phát triển R7.4.4–V8; `mqttset` và `mqtt_ids2020` có các đoạn gói tách biệt từ cùng nguồn capture dev của EEFP.)*

| Dataset | Gói tin | F1 PyTorch FP32 → **Q8_0** (Δ) | Recall FP32 → **Q8_0** (Δ) | FPR FP32 → **Q8_0** (Δ) | ΔFP / ΔFN | EE% FP32 → **Q8_0** | Thời gian PyTorch → **ONNX Q8_0** | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **mqtt_ids2020_260k** *(nhãn tác giả)* | 260,000 | 93.062% → **95.279%** (+2.217) | 99.978% → **99.978%** (+0.000) | 11.854% → **7.872%** (−3.982) | **−5,664 / 0** | 79.04% → **80.10%** | 187.1s → **67.2s** | 243.47 MB |
| **gothx_v1** *(cross-domain, 0 gói train)* | 298,561 | 97.881% → **97.930%** (+0.049) | 99.851% → **99.844%** (−0.007) | 2.057% → **2.003%** (−0.054) | **−108 / +7** | 66.84% → **64.75%** | 247.1s → **98.8s** | 244.23 MB |
| **mqttset** *(cross-domain, tách gói)* | 285,240 | 98.033% → **99.391%** (+1.358) | 99.995% → **99.993%** (−0.002) | 1.708% → **0.519%** (−1.189) | **−2,378 / +2** | 75.03% → **74.59%** | 246.4s → **126.8s** | 195.65 MB |
| **edge** *(source-domain)* | 400,000 | 99.763% → **99.776%** (+0.013) | 99.986% → **99.987%** (+0.002) | 0.460% → **0.436%** (−0.023) | **−47 / −4** | 82.27% → **83.22%** | 308.2s → **169.3s** | 196.83 MB |
| **TỔNG 4 DATASET** | **1,243,801** | **Cải thiện rõ sau 07/12** | **≥ 99.84% ở mọi bộ** | **Giảm mạnh tổng FP (−8,197)** | **−8,197 FP / +5 FN** | **76.23% → 76.15%** | **988.8s → 462.1s (−53.27%)** | **195–244 MB** |

---

### 3.3. Đối chứng công bằng trên CÙNG PHIÊN BẢN CODE: V8.1 ONNX `FP32` vs. V8.1 ONNX `Q8_0` (`W8A32`)
Nguồn: `benchmark_4ds_fp32/COMPARISON_INT8_VS_FP32_4DS.json` (đo lại 15/12/2026 trên cùng codebase) và `benchmark_4ds_int8_ptq_mixed/COMPARISON_INT8_VS_FP32_4DS.json`.

| Dataset | Gói tin | F1 `FP32` → **`Q8_0`** | Recall `FP32` → **`Q8_0`** | FPR `FP32` → **`Q8_0`** | ΔFP / ΔFN (`Q8_0` vs `FP32`) | Decoder Rows `FP32` → **`Q8_0`** | EE% `FP32` → **`Q8_0`** | Time `FP32` / `Q8_0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **mqtt_ids2020_260k** | 260,000 | 95.279% → **95.279%** | 99.978% → **99.978%** | 7.872% → **7.872%** | **+0 / +0** | 28,826 → 28,826 | 80.04% → 80.10% | 81.6s / 67.2s |
| **gothx_v1** | 298,561 | 97.935% → **97.930%** | 99.851% → **99.844%** | 2.002% → **2.003%** | **+3 / +7** | 43,856 → 50,072 | 66.88% → 64.75% | 131.5s / 98.8s |
| **mqttset** | 285,240 | 99.391% → **99.391%** | 99.993% → **99.993%** | 0.519% → **0.519%** | **+0 / +0** | 26,631 → 26,631 | 74.59% → 74.59% | 155.0s / 126.8s |
| **edge** | 400,000 | 99.777% → **99.776%** | 99.987% → **99.987%** | 0.435% → **0.436%** | **+3 / +0** | 25,961 → 25,963 | 82.46% → 83.22% | 152.7s / 169.3s |
| **TỔNG 4 DATASET** | **1,243,801** | **Khớp gần như tuyệt đối** | **Khớp gần như tuyệt đối** | **Khớp gần như tuyệt đối** | **+6 FP / +7 FN** | **125,274 → 131,492** | **76.41% → 76.15%** | **520.7s / 462.1s** |

> **Kết luận khoa học:** Trên cùng phiên bản code, nén trọng số 8-bit `Q8_0 (W8A32)` giữ gần như nguyên vẹn độ chính xác (`ΔFP = +6`, `ΔFN = +7` trên `1,243,801` gói) và nén dung lượng mạng `2.82×` (`182.33 KB → 64.59 KB`). Vì tầng neural chỉ chiếm `< 1%` thời gian xử lý mỗi gói, `Q8_0` **không tự tạo ra gia tốc đáng kể** — mức tăng tốc tổng thể so với PyTorch (`988.8s → ~462–521s`) đến từ loại bỏ PyTorch và tối ưu pipeline Python/ONNX.

---

### 3.4. Khảo sát đánh đổi Kích thước cửa sổ – Độ trễ phát hiện – F1 (`T9`)
Nguồn: `LATENCY_TRADEOFF_REPORT.md` (trên `68.380` gói GothX v1, `int8_ptq_mixed`, 1 luồng CPU).

| `max_packets` | `max_buffer_s` | `adaptive_flush_s` | F1 (%) | Recall (%) | FPR (%) | p50 (s) | p95 (s) | p99 (s) | Max (s) | Throughput (pkt/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 30 | — | 97.641% | 99.457% | 3.025% | 2.329 | 12.016 | 13.347 | 30.000 | 1819.5 |
| 1000 | 30 | 2.0 | 97.634% | 99.457% | 3.035% | 2.303 | 12.016 | 13.347 | 30.000 | 2679.2 |
| 512 | 10 | 2.0 | 98.115% | 99.676% | 2.488% | 1.109 | 6.200 | 6.916 | 10.000 | 2372.2 |
| **256 (`--realtime-profile`)** | **5** | **2.0** | **97.937%** | **99.464%** | **2.592%** | **0.574** | **3.155** | **3.512** | **5.000** | **1307.5** |
| 128 | 2 | 2.0 | 87.462% | 99.323% | 19.725% | 0.229 | 1.561 | 1.916 | 2.000 | 1992.5 |

* Cấu hình mặc định `--realtime-profile` (`max_packets=256, max_buffer_seconds=5.0, adaptive_flush_seconds=2.0`) giảm độ trễ `p50` từ `2.329s → 0.574s` (**4.06×**), `p95` từ `12.016s → 3.155s`, đồng thời đạt `F1 = 97.937%`. Xuống tới `128` gói/cửa sổ, F1 sụt mạnh xuống `87.462%` (`FPR = 19.725%`) do thiếu mẫu cho thống kê đặc trưng cửa sổ `flow.*` và `AT`.

---

## 4. Kết quả đo thực tế trên phần cứng Raspberry Pi 4 (4GB, ARM64 `aarch64`)

Nguồn: `RPI4_BENCHMARK_REPORT.json` (đo trực tiếp trên **Raspberry Pi 4 Model B 4GB**, `Linux-6.18.50+rpt-rpi-v8-aarch64`, Python `3.13.5`, xung CPU `1.80 GHz`, `3605.9 MB` RAM trống đầu phiên, `37.9°C`, không có PyTorch/Pandas).

### 4.1. Micro-Benchmark riêng 5 mạng Neural trên ARM64 (Batch = 256)

| Precision | Threads | Model Size (KB) | Enc256 (ms) | Dec256 (ms) | EEFP1_256 (ms) | Clean RSS (MB) | Startup (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 1 | 182.33 | 1.1400 | 1.1311 | 0.1224 | 164.15 | 3.463 |
| `int8_w8a32_qat` | 1 | **53.50** | 1.2122 | 1.1902 | 0.1305 | 163.32 | 3.219 |
| `int8_dynamic` | 1 | 65.44 | 0.9843 | 0.9601 | 0.1988 | 163.86 | 3.237 |
| `fp32` | 2 | 182.33 | 0.6059 | 0.6543 | 0.0972 | 164.42 | 3.209 |
| **`int8_w8a32_qat`** | 2 | **53.50** | **0.6754** | **0.6882** | **0.1052** | **164.93** | **3.210** |
| `int8_dynamic` | 2 | 65.44 | 0.6724 | 0.6193 | 0.1754 | 164.23 | 3.247 |

### 4.2. Đánh giá End-to-End Pipeline trên GothX v1 (`68.380` gói) tại Raspberry Pi 4 (Đợt đo 24/11/2026 — trước tối ưu pipeline)

| Cấu hình trên Pi 4 | Gói tin | Exit 1 / 2 / 3 | EE Rate | Decoder Rows | Time (s) | Throughput (pkt/s) | Peak RSS (MB) | Temp sau chạy | Throttled |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `fp32_t1` *(ONNX FP32)* | 68,380 | 44,160 / 3,925 / 20,295 | 68.29% | 10,448 | 174.83s | 391.1 | 226.85 | `41.8°C` | `0x0` |
| `fp32_t2` *(ONNX FP32)* | 68,380 | 44,160 / 3,925 / 20,295 | 68.29% | 10,448 | 172.37s | 396.7 | 226.93 | `41.3°C` | `0x0` |
| `int8_w8a32_qat_t1` | 68,380 | **44,160 / 3,925 / 20,295** | **68.29%** | **10,448** | 185.67s | 368.3 | 226.68 | `41.3°C` | `0x0` |
| **`int8_w8a32_qat_t2`** | **68,380** | **44,160 / 3,925 / 20,295** | **68.29%** | **10,448** | **176.88s** | **386.6** | **227.00** | **`42.3°C`** | **`0x0`** |
| `int8_dynamic_t1` *(PTQ)* | 68,380 | 44,162 / 6,414 / 17,804 | 72.81% | 10,051 | 177.23s | 385.8 | 226.35 | `40.4°C` | `0x0` |
| `int8_dynamic_t2` *(PTQ)* | 68,380 | 44,162 / 6,414 / 17,804 | 72.81% | 10,051 | 177.95s | 384.3 | 226.69 | `39.9°C` | `0x0` |

### Nhận xét từ thực nghiệm trên Raspberry Pi 4
1. **Nút thắt tốc độ nằm ở tầng Python xử lý gói & phiên, không nằm ở mạng neural:** Mạng neural (`Enc256 + Dec256 + EEFP1_256 ≈ 2.36 ms / 256 gói ≈ 9.2 µs/gói`) chỉ chiếm **`< 1%`** thời gian xử lý mỗi gói (`~1.380 µs/gói` ở `723.8 pkt/s`), phần còn lại là parse gói, `SessionInspector` và `cKDTree`.
2. **Đợt đo sau tối ưu pipeline (`03/12/2026`, `Q8_0 W8A32`):** Đạt **`723.8 pkt/s` (`94.47s` cho `68.380` gói)**, `F1 = 97.627%`, `Recall = 99.457%`, `FPR = 3.045%`, `Peak RAM = 230.20 MB`, `42.8°C`, `throttled = 0x0`. Mức nhanh gấp `2.12×` so với `r746_no_eefp_fp32_t1` (`200.10s`, đo đợt `24/11`) là nhờ **tối ưu pipeline Python/ONNX ngày 03/12**, **không phải do `Q8_0`** (cần đo lặp `≥ 5` lần cùng phiên bản code theo chuẩn ablation nếu muốn kết luận tỷ lệ tăng tốc chính thức trên Pi 4).

---

## 5. Tài liệu triển khai
* Gói triển khai RPi4: **`V8_1_RPi4_Deploy.tar.gz`** (`DEPLOY_MANIFEST.json`).
* Hướng dẫn lệnh SSH / `scp`, `--realtime-profile` & chạy live: **`README_RPI4.md`**.
* Tài liệu đối chiếu nguồn gốc artifact & giải trình kỹ thuật: **`TRA_LOI_CAU_HOI.md`**.
