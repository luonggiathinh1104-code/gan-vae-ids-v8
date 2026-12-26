# Full End-to-End 3-Seed Stability (`V8.5.3 FP32`, max `100` Epochs `patience=10`, Zero-Overlap Refit + Clean 6-Split T3)

- **Created (UTC):** `2026-12-26T11:30:03Z`
- **Seeds:** `[20261217, 20261218, 20261219]` | **Training:** Stage-1 GAN-VAE `epochs_max=100, patience=10` (benign-only `50,000` Edge pkts) → ONNX export → benign-only Diversity/Quality refit (`train_benign_edge` ONLY, `50,000` pkts, `0` overlap with `dev_unlabeled`) → clean 6-split T3 (`δ_exit=0.025`, `140,000` pkts) → canonical `run_v8_edge.py` (`V8.5.3 FP32`).
- **Note:** Original frozen checkpoint (`seed=104`) trained on full `DNN_EDGE_PCAP` (~1.2 GB). These 3 seeds train end-to-end from the portable `50,000`-packet benign Edge slice set with strict zero-overlap between refit and T3 Conformal/LTT calibration.

## Per-Seed Results

| Seed | Best / Run Ep | Val MSE | Threshold | Refit Grps (Div/QE) | `t4_blind_8h` F1 | FPR | MCC | `Exp 1.3` F1 | FPR | MCC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20261217` | 40/50 | 0.0000786 | 1.1616 | 3/3 | 98.561% | 3.781% | 0.9669 | 99.210% | 12.108% | 0.9301 |
| `20261218` | 54/64 | 0.0000668 | 1.1792 | 3/3 | 98.573% | 3.750% | 0.9672 | 99.192% | 12.390% | 0.9285 |
| `20261219` | 50/60 | 0.0000900 | 1.1771 | 3/3 | 98.574% | 3.746% | 0.9672 | 99.195% | 12.346% | 0.9287 |

## Aggregate (`mean ± SD`, `n = 3`)

| Dataset | F1 (mean ± SD) | FPR (mean ± SD) | MCC (mean ± SD) | Recall (mean ± SD) |
|---|---:|---:|---:|---:|
| `t4_blind_8h` | 98.569% ± 0.007% | 3.759% ± 0.019% | 0.9671 ± 0.0002 | 100.000% ± 0.000% |
| `exp_1_3` | 99.199% ± 0.010% | 12.281% ± 0.152% | 0.9291 ± 0.0009 | 100.000% ± 0.000% |
