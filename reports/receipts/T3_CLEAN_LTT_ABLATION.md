# T3-Clean-6Split LTT Ablation (Zero `runtime/` Edits)

- **Thời điểm:** `2026-12-25T09:09:31.781298+00:00` | **Tổng thời gian:** `491.6s`
- **6 phân vùng rời nhau (pairwise overlap = 0):** `['mlp_train', 'early_stop_val', 'conformal_cal', 'ltt_exit1_cal', 'ltt_exit2_cal', 'dev_audit_holdout']` với biên `[0.0, 0.45, 0.58, 0.7, 0.82, 0.92, 1.0]`
- **Union bound 2 exit:** `delta_total = 0.05`, `delta_per_exit = 0.025`
- **Harness parity trên `exp_1_3` (`orig_t3` vs `EXP_1_3_REPORT.json`):** `True` (ΔTP=0, ΔFP=0, ΔTN=0, ΔFN=0)

## 1. Kiểm toán trên `dev_audit_holdout` (11,200 gói chưa từng chạm, `epsilon=0.01`)

- **Exit 1:** `tau=[0.01, 0.98]`, valid=`True`, EE=`76.93%`, `R_joint=2.446%`, `R_cond=3.180%`
- **Exit 2:** `tau=[0.45, 0.995]`, valid=`True`, EE=`20.86%`, `R_joint=0.045%`, `R_cond=0.214%`
- **Cascade:** EE=`97.79%`, `R_joint=2.491%`, `R_cond=2.547%`

## 2. Đối chứng trực tiếp Original T3 vs T3-Clean-6Split (`Q8_0 W8A32`, `ort_threads=1`)

| Dataset | Profile | Orig F1 | Clean F1 | Orig FPR | Clean FPR | ΔFP | ΔFN | Orig EE% | Clean EE% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp_1_3` | `V8.5.3(512/10s)` | 99.254% | 99.254% | 11.066% | 11.066% | +0 | +0 | 30.16% | 29.88% |
| `exp_1_2b` | `V8.5.3(512/10s)` | 99.685% | 99.685% | 6.648% | 6.648% | +0 | +0 | 34.79% | 34.80% |
| `t4_blind_8h` | `V8.5.2+T3(1000/30s)` | 98.367% | 98.367% | 4.254% | 4.254% | +0 | +0 | 45.40% | 45.41% |
| `4ds_mqtt_ids2020_260k` | `V8.5.2+T3(1000/30s)` | 95.628% | 95.802% | 7.279% | 6.975% | -432 | +0 | 53.27% | 54.67% |
| `4ds_gothx_v1` | `V8.5.2+T3(1000/30s)` | 97.985% | 97.963% | 1.977% | 1.994% | +34 | +11 | 37.75% | 40.36% |
| `4ds_mqttset` | `V8.5.2+T3(1000/30s)` | 99.964% | 99.964% | 0.028% | 0.028% | +0 | +0 | 27.78% | 42.98% |
| `4ds_edge` | `V8.5.2+T3(1000/30s)` | 99.770% | 99.766% | 0.454% | 0.453% | -2 | +17 | 78.83% | 82.64% |
