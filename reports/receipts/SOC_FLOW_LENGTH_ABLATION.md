# Phân bố độ dài Flow & Ablation ngưỡng cảnh báo tối thiểu `CausalSocFlowCorrelator`

- **Thời điểm:** `2026-12-25T09:17:22.506116+00:00` | **Tổng thời gian:** `457.8s`

## 1. Phân bố số gói trên mỗi Attack Flow (nguyên nhân gốc của Recall thấp trên `Edge`/`IDS2020`)

| Dataset / View | Attack Flows | Mean | p50 | p95 | 1 pkt | 2 pkt | 3–4 pkt | 5–9 pkt | ≥10 pkt | `<5 pkt %` | `<10 pkt %` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t4_v852_t3_q8_0` / `locked_tol_0_25s` | 15,175 | 46.01 | 18.0 | 28.0 | 0 | 1 | 0 | 6,376 | 8,798 | 0.01% | 42.02% |
| `t4_v852_t3_q8_0` / `audit_clock_skew_tol_1_5s` | 15,309 | 45.69 | 14.0 | 28.0 | 0 | 1 | 0 | 6,510 | 8,798 | 0.01% | 42.53% |
| `exp12b_v853_q8_0` / `locked_tol_2_0s` | 6,177 | 26.61 | 9.0 | 10.0 | 0 | 790 | 66 | 5,004 | 317 | 13.86% | 94.87% |
| `exp13_v853_q8_0` / `idle_split_30s_tol_1_5s` | 6,783 | 25.39 | 9.0 | 10.0 | 0 | 1,048 | 65 | 5,293 | 377 | 16.41% | 94.44% |
| `4ds_mqtt_ids2020_260k_q8_0` / `official_4ds` | 15,877 | 7.13 | 2.0 | 27.0 | 2,992 | 6,353 | 3 | 749 | 5,780 | 58.88% | 63.60% |
| `4ds_gothx_v1_q8_0` / `official_4ds` | 64 | 1549.70 | 10.0 | 6901.5 | 1 | 0 | 23 | 2 | 38 | 37.50% | 40.62% |
| `4ds_mqttset_q8_0` / `official_4ds` | 3,372 | 25.28 | 10.0 | 11.0 | 0 | 0 | 41 | 1,065 | 2,266 | 1.22% | 32.80% |
| `4ds_edge_q8_0` / `official_4ds` | 132,398 | 1.52 | 1.0 | 2.0 | 107,980 | 20,961 | 435 | 1,442 | 1,580 | 97.72% | 98.81% |

## 2. Đường cong đánh đổi Recall / FPR theo ngưỡng cảnh báo tối thiểu

| Dataset / View | Rule | TP/FP/TN/FN | Recall | FPR | F1 | MCC |
|---|---|---|---:|---:|---:|---:|
| `t4_v852_t3_q8_0` / `locked_tol_0_25s` | `majority_vote_raw` | 15,175/253/143/0 | 100.00% | 63.89% | 99.17% | 0.596 |
| `t4_v852_t3_q8_0` / `locked_tol_0_25s` | `suppress_w1_w5_majority` | 15,175/253/143/0 | 100.00% | 63.89% | 99.17% | 0.596 |
| `t4_v852_t3_q8_0` / `locked_tol_0_25s` | `soc_min_tcp1_nontcp1` | 15,175/253/143/0 | 100.00% | 63.89% | 99.17% | 0.596 |
| `t4_v852_t3_q8_0` / `locked_tol_0_25s` | `soc_min_tcp2_nontcp5` | 15,175/147/249/0 | 100.00% | 37.12% | 99.52% | 0.789 |
| `t4_v852_t3_q8_0` / `locked_tol_0_25s` | `soc_min_tcp3_nontcp5` | 15,175/147/249/0 | 100.00% | 37.12% | 99.52% | 0.789 |
| `t4_v852_t3_q8_0` / `locked_tol_0_25s` | `soc_v2_default` | 15,175/139/257/0 | 100.00% | 35.10% | 99.54% | 0.802 |
| `t4_v852_t3_q8_0` / `locked_tol_0_25s` | `soc_min_tcp10_nontcp10` | 15,174/139/257/1 | 99.99% | 35.10% | 99.54% | 0.800 |
| `t4_v852_t3_q8_0` / `audit_clock_skew_tol_1_5s` | `majority_vote_raw` | 15,309/119/143/0 | 100.00% | 45.42% | 99.61% | 0.736 |
| `t4_v852_t3_q8_0` / `audit_clock_skew_tol_1_5s` | `suppress_w1_w5_majority` | 15,309/119/143/0 | 100.00% | 45.42% | 99.61% | 0.736 |
| `t4_v852_t3_q8_0` / `audit_clock_skew_tol_1_5s` | `soc_min_tcp1_nontcp1` | 15,309/119/143/0 | 100.00% | 45.42% | 99.61% | 0.736 |
| `t4_v852_t3_q8_0` / `audit_clock_skew_tol_1_5s` | `soc_min_tcp2_nontcp5` | 15,309/13/249/0 | 100.00% | 4.96% | 99.96% | 0.974 |
| `t4_v852_t3_q8_0` / `audit_clock_skew_tol_1_5s` | `soc_min_tcp3_nontcp5` | 15,309/13/249/0 | 100.00% | 4.96% | 99.96% | 0.974 |
| `t4_v852_t3_q8_0` / `audit_clock_skew_tol_1_5s` | `soc_v2_default` | 15,309/5/257/0 | 100.00% | 1.91% | 99.98% | 0.990 |
| `t4_v852_t3_q8_0` / `audit_clock_skew_tol_1_5s` | `soc_min_tcp10_nontcp10` | 15,308/5/257/1 | 99.99% | 1.91% | 99.98% | 0.988 |
| `exp12b_v853_q8_0` / `locked_tol_2_0s` | `majority_vote_raw` | 6,177/56/17/0 | 100.00% | 76.71% | 99.55% | 0.480 |
| `exp12b_v853_q8_0` / `locked_tol_2_0s` | `suppress_w1_w5_majority` | 6,177/52/21/0 | 100.00% | 71.23% | 99.58% | 0.534 |
| `exp12b_v853_q8_0` / `locked_tol_2_0s` | `soc_min_tcp1_nontcp1` | 6,177/52/21/0 | 100.00% | 71.23% | 99.58% | 0.534 |
| `exp12b_v853_q8_0` / `locked_tol_2_0s` | `soc_min_tcp2_nontcp5` | 6,177/2/71/0 | 100.00% | 2.74% | 99.98% | 0.986 |
| `exp12b_v853_q8_0` / `locked_tol_2_0s` | `soc_min_tcp3_nontcp5` | 6,177/2/71/0 | 100.00% | 2.74% | 99.98% | 0.986 |
| `exp12b_v853_q8_0` / `locked_tol_2_0s` | `soc_v2_default` | 6,177/0/73/0 | 100.00% | 0.00% | 100.00% | 1.000 |
| `exp12b_v853_q8_0` / `locked_tol_2_0s` | `soc_min_tcp10_nontcp10` | 6,176/0/73/1 | 99.98% | 0.00% | 99.99% | 0.993 |
| `exp13_v853_q8_0` / `idle_split_30s_tol_1_5s` | `majority_vote_raw` | 6,783/12/80/0 | 100.00% | 13.04% | 99.91% | 0.932 |
| `exp13_v853_q8_0` / `idle_split_30s_tol_1_5s` | `suppress_w1_w5_majority` | 6,783/0/92/0 | 100.00% | 0.00% | 100.00% | 1.000 |
| `exp13_v853_q8_0` / `idle_split_30s_tol_1_5s` | `soc_min_tcp1_nontcp1` | 6,783/0/92/0 | 100.00% | 0.00% | 100.00% | 1.000 |
| `exp13_v853_q8_0` / `idle_split_30s_tol_1_5s` | `soc_min_tcp2_nontcp5` | 6,783/0/92/0 | 100.00% | 0.00% | 100.00% | 1.000 |
| `exp13_v853_q8_0` / `idle_split_30s_tol_1_5s` | `soc_min_tcp3_nontcp5` | 6,783/0/92/0 | 100.00% | 0.00% | 100.00% | 1.000 |
| `exp13_v853_q8_0` / `idle_split_30s_tol_1_5s` | `soc_v2_default` | 6,783/0/92/0 | 100.00% | 0.00% | 100.00% | 1.000 |
| `exp13_v853_q8_0` / `idle_split_30s_tol_1_5s` | `soc_min_tcp10_nontcp10` | 6,783/0/92/0 | 100.00% | 0.00% | 100.00% | 1.000 |
| `4ds_mqtt_ids2020_260k_q8_0` / `official_4ds` | `majority_vote_raw` | 15,877/1,404/9,245/0 | 100.00% | 13.18% | 95.77% | 0.893 |
| `4ds_mqtt_ids2020_260k_q8_0` / `official_4ds` | `suppress_w1_w5_majority` | 15,877/1,164/9,485/0 | 100.00% | 10.93% | 96.46% | 0.911 |
| `4ds_mqtt_ids2020_260k_q8_0` / `official_4ds` | `soc_min_tcp1_nontcp1` | 15,877/1,165/9,484/0 | 100.00% | 10.94% | 96.46% | 0.911 |
| `4ds_mqtt_ids2020_260k_q8_0` / `official_4ds` | `soc_min_tcp2_nontcp5` | 12,883/346/10,303/2,994 | 81.14% | 3.25% | 88.52% | 0.764 |
| `4ds_mqtt_ids2020_260k_q8_0` / `official_4ds` | `soc_min_tcp3_nontcp5` | 6,531/336/10,313/9,346 | 41.13% | 3.16% | 57.43% | 0.425 |
| `4ds_mqtt_ids2020_260k_q8_0` / `official_4ds` | `soc_v2_default` | 6,529/19/10,630/9,348 | 41.12% | 0.18% | 58.23% | 0.465 |
| `4ds_mqtt_ids2020_260k_q8_0` / `official_4ds` | `soc_min_tcp10_nontcp10` | 5,781/18/10,631/10,096 | 36.41% | 0.17% | 53.34% | 0.430 |
| `4ds_gothx_v1_q8_0` / `official_4ds` | `majority_vote_raw` | 41/446/12,186/23 | 64.06% | 3.53% | 14.88% | 0.223 |
| `4ds_gothx_v1_q8_0` / `official_4ds` | `suppress_w1_w5_majority` | 41/446/12,186/23 | 64.06% | 3.53% | 14.88% | 0.223 |
| `4ds_gothx_v1_q8_0` / `official_4ds` | `soc_min_tcp1_nontcp1` | 41/447/12,185/23 | 64.06% | 3.54% | 14.86% | 0.223 |
| `4ds_gothx_v1_q8_0` / `official_4ds` | `soc_min_tcp2_nontcp5` | 40/21/12,611/24 | 62.50% | 0.17% | 64.00% | 0.638 |
| `4ds_gothx_v1_q8_0` / `official_4ds` | `soc_min_tcp3_nontcp5` | 40/21/12,611/24 | 62.50% | 0.17% | 64.00% | 0.638 |
| `4ds_gothx_v1_q8_0` / `official_4ds` | `soc_v2_default` | 40/21/12,611/24 | 62.50% | 0.17% | 64.00% | 0.638 |
| `4ds_gothx_v1_q8_0` / `official_4ds` | `soc_min_tcp10_nontcp10` | 40/20/12,612/24 | 62.50% | 0.16% | 64.52% | 0.644 |
| `4ds_mqttset_q8_0` / `official_4ds` | `majority_vote_raw` | 3,371/0/10/1 | 99.97% | 0.00% | 99.99% | 0.953 |
| `4ds_mqttset_q8_0` / `official_4ds` | `suppress_w1_w5_majority` | 3,371/0/10/1 | 99.97% | 0.00% | 99.99% | 0.953 |
| `4ds_mqttset_q8_0` / `official_4ds` | `soc_min_tcp1_nontcp1` | 3,371/0/10/1 | 99.97% | 0.00% | 99.99% | 0.953 |
| `4ds_mqttset_q8_0` / `official_4ds` | `soc_min_tcp2_nontcp5` | 3,371/0/10/1 | 99.97% | 0.00% | 99.99% | 0.953 |
| `4ds_mqttset_q8_0` / `official_4ds` | `soc_min_tcp3_nontcp5` | 3,371/0/10/1 | 99.97% | 0.00% | 99.99% | 0.953 |
| `4ds_mqttset_q8_0` / `official_4ds` | `soc_v2_default` | 3,371/0/10/1 | 99.97% | 0.00% | 99.99% | 0.953 |
| `4ds_mqttset_q8_0` / `official_4ds` | `soc_min_tcp10_nontcp10` | 3,371/0/10/1 | 99.97% | 0.00% | 99.99% | 0.953 |
| `4ds_edge_q8_0` / `official_4ds` | `majority_vote_raw` | 132,394/39/6,098/4 | 100.00% | 0.64% | 99.98% | 0.996 |
| `4ds_edge_q8_0` / `official_4ds` | `suppress_w1_w5_majority` | 132,394/39/6,098/4 | 100.00% | 0.64% | 99.98% | 0.996 |
| `4ds_edge_q8_0` / `official_4ds` | `soc_min_tcp1_nontcp1` | 132,395/40/6,097/3 | 100.00% | 0.65% | 99.98% | 0.996 |
| `4ds_edge_q8_0` / `official_4ds` | `soc_min_tcp2_nontcp5` | 24,412/23/6,114/107,986 | 18.44% | 0.37% | 31.13% | 0.098 |
| `4ds_edge_q8_0` / `official_4ds` | `soc_min_tcp3_nontcp5` | 3,455/21/6,116/128,943 | 2.61% | 0.34% | 5.09% | 0.030 |
| `4ds_edge_q8_0` / `official_4ds` | `soc_v2_default` | 3,020/10/6,127/129,378 | 2.28% | 0.16% | 4.46% | 0.030 |
| `4ds_edge_q8_0` / `official_4ds` | `soc_min_tcp10_nontcp10` | 1,578/10/6,127/130,820 | 1.19% | 0.16% | 2.36% | 0.020 |
