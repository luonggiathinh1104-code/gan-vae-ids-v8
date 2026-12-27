# Ablation Hậu Nghiệm — Đóng góp biên của EEFP Exit 2 (`V8.5.3 FP32` đóng băng)

- **Thời điểm (UTC):** `2026-12-27T08:18:11Z` | **Host:** `ThinhLuong (AMD64)` | **Bucket:** `canonical_v1`
- **Cấu hình giữ cố định:** `V8.5.3 FP32`, `ort_threads=1`, `512/10s`, `--at-v2`, `--continuous-stream`. Biến duy nhất thay đổi: `--disable-eefp-exit2`.

## 1. So sánh hiệu năng tổng thể (`Full` vs `--disable-eefp-exit2`)

| Dataset | Cấu hình | F1 | FPR | FP | FN | EE_engine | Decoder rows | Thời gian (s) | Δs (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `t4_blind_8h` | `Full` | 99.364% | 1.577% | 8,506 | 428 | 59.14% | 148,930 | 589.80 | — |
| `t4_blind_8h` | `No EEFP Exit 2` | 99.364% | 1.577% | 8,506 | 428 | 48.07% | 148,930 | 584.30 | -0.94% |
| `exp_1_3` | `Full` | 99.254% | 11.066% | 2,507 | 82 | 63.43% | 11,361 | 77.69 | — |
| `exp_1_3` | `No EEFP Exit 2` | 99.254% | 11.066% | 2,507 | 82 | 43.97% | 11,361 | 86.17 | +9.85% |
| `dev_benign_80k` | `Full` | 0.000% | 6.053% | 4,842 | 0 | 39.24% | 12,214 | 51.60 | — |
| `dev_benign_80k` | `No EEFP Exit 2` | 0.000% | 6.053% | 4,842 | 0 | 32.23% | 12,214 | 42.31 | -21.95% |

## 2. Truy vết quyết định 4 ô trên nhóm `eefp_exit2_*` (Decision Fidelity vs Classification Accuracy)

| Dataset | Số gói `eefp_exit2` | Cả 2 đúng | Exit 2 sai → Tắt đúng | Exit 2 đúng → Tắt sai | Cả 2 sai | Độ trung thực (Fidelity) |
|---|---:|---:|---:|---:|---:|---:|
| `t4_blind_8h` | 136,691 | 135,402 | 0 | 0 | 1,289 | 100.0000% |
| `exp_1_3` | 33,886 | 33,886 | 0 | 0 | 0 | 100.0000% |
| `dev_benign_80k` | 5,055 | 4,359 | 0 | 0 | 696 | 100.0000% |
