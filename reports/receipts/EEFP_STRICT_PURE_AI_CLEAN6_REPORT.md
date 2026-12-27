# Huấn luyện lại EEFP `Strict Pure-AI + Clean-6Split Whole-Window Disjoint` (`T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227`)

- **Thời điểm (UTC):** `2026-12-27T15:55:09Z` | **Seed:** `20261227` | **Train:** `12.46s`
- **Cache mới:** `140,000` dòng (`SHA-256=5d0051382a9d8fda...`), **`definite_attack=0`**, **`max|unsupported/behavior_bad/protocol_error|=0.0`**
- **Disjointness 6-split (nguyên cửa sổ):** `15/15` cặp row overlap = `0`, **`shared_windows_total=0`**, `delta_1=delta_2=0.025`
- **Công khai nguồn gốc routing:** `preserve_unverified_source_alerts=True` (chỉ bảo toàn cảnh báo GAN-VAE nguồn đóng băng trên phiên chưa xác thực, `0` luật ép nhãn Attack).

## 1. Kiểm toán LTT trên tập `dev_audit_holdout` (8,627 gói, `eps=0.01`, `alpha=0.01`)

| Exit | `tau_low` | `tau_high` | Valid | EE Rate | Disagreements | `r_joint` | `r_conditional` |
|---|---:|---:|:---:|---:|---:|---:|---:|
| Exit 1 | `0.005` | `2.0` | YES | 42.08% | 1 | 0.012% | 0.028% |
| Exit 2 | `0.35` | `0.995` | YES | 36.61% | 4 | 0.046% | 0.127% |
| **Cascade** | — | — | — | **78.68%** | **5** | **0.058%** | **0.074%** |

## 2. Kiểm toán 3 chỉ số Conformal phân biệt trên `hold_ben` (`alpha=0.01`)

- **Tỷ lệ `p <= alpha` trong nhóm dự đoán âm (`~y`):** Exit-1 `0/3631` = **`0.000%`**; Exit-2 `44/5232` = **`0.841%`**
- **Tỷ lệ `p <= alpha` trên TOÀN BỘ `hold_ben` (5,459):** Exit-1 **`33.486%`**; Exit-2 **`4.964%`** (ứng viên `y2=1` lành qua cổng p-value: `227/227`)
- **FPR mô phỏng có điều kiện trên nhóm benign thoát tại từng Exit (`eps=0.01`):** Exit-1 `0/3630` = **`0.000%`**; Exit-2 `62/1620` = **`3.827%`**

## 3. Artifact xuất bản (không ghi đè GAN-VAE nền & legacy EEFP)

| File | Bytes | SHA-256 (16 ký tự đầu) |
|---|---:|---|
| `eefp_conformal_strict_pure_ai.pkl` | 10,145 | `641f4870667c3f36...` |
| `models/fp32/eefp_exit1_conformal.onnx` | 5,820 | `4a2ffee5e6191ea2...` |
| `models/int8_ptq_mixed/eefp_exit1_conformal.onnx` | 3,048 | `dfe8a37cd1b6ad89...` |
| `models/fp32/eefp_exit2_conformal.onnx` | 7,356 | `babe12d246ff7a03...` |
| `models/int8_ptq_mixed/eefp_exit2_conformal.onnx` | 3,528 | `fbde5103c85af8ef...` |
