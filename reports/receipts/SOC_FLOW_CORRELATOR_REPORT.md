# Đánh giá `CausalSocFlowCorrelator` v2 (Zero-IP / Zero-Port, Strictly Causal)

- **Thời điểm:** `2026-12-24T09:51:55.329339+00:00` | **Thời gian chạy:** `445.4s`
- **Nguyên tắc:** Không sửa `runtime/`, không sửa `LOCK.json`, không hardcode IP/port.

## 1. Forensic Clock-Skew Audit (`t4_blind_8h`)
- Số flow từ IP tấn công bị kẹt dưới `tol=0.25s`: **`134`** (`1206` gói, max gap `1.291s`).

## 2. Kết quả chi tiết theo từng tập dữ liệu & quy tắc SOC

| Run | View | Rule | TP/FP/TN/FN | Flow F1 | Flow Rec | Flow FPR | MCC | Ben7.67h (/h) | AtkMix FP |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `t4_v852_t3_q8_0` | `locked_tol_0_25s` | `any_alert_raw` | 15,175/395/1/0 | 98.72% | 100.00% | 99.75% | 0.050 | 174/174 (22.69/h) | 221/222 |
| `t4_v852_t3_q8_0` | `locked_tol_0_25s` | `majority_vote_raw` | 15,175/253/143/0 | 99.17% | 100.00% | 63.89% | 0.596 | 48/174 (6.26/h) | 205/222 |
| `t4_v852_t3_q8_0` | `locked_tol_0_25s` | `suppress_w1_w5_sustained_5pkt_50pct` | 15,174/153/243/1 | 99.50% | 99.99% | 38.64% | 0.778 | 7/174 (0.91/h) | 146/222 |
| `t4_v852_t3_q8_0` | `locked_tol_0_25s` | `suppress_w1_w5_sustained_10pkt_50pct` | 8,795/17/379/6,380 | 73.33% | 57.96% | 4.29% | 0.170 | 5/174 (0.65/h) | 12/222 |
| `t4_v852_t3_q8_0` | `locked_tol_0_25s` | `causal_proto_rate_soc_v2` | 15,175/139/257/0 | 99.54% | 100.00% | 35.10% | 0.802 | 3/174 (0.39/h) | 136/222 |
| `t4_v852_t3_q8_0` | `locked_tol_0_25s` | `causal_proto_rate_soc_v2_online` | 15,175/258/138/0 | 99.16% | 100.00% | 65.15% | 0.585 | 106/174 (13.82/h) | 152/222 |
| `t4_v852_t3_q8_0` | `audit_clock_skew_tol_1_5s` | `any_alert_raw` | 15,309/261/1/0 | 99.15% | 100.00% | 99.62% | 0.061 | 174/174 (22.69/h) | 87/88 |
| `t4_v852_t3_q8_0` | `audit_clock_skew_tol_1_5s` | `majority_vote_raw` | 15,309/119/143/0 | 99.61% | 100.00% | 45.42% | 0.736 | 48/174 (6.26/h) | 71/88 |
| `t4_v852_t3_q8_0` | `audit_clock_skew_tol_1_5s` | `suppress_w1_w5_sustained_5pkt_50pct` | 15,308/19/243/1 | 99.93% | 99.99% | 7.25% | 0.960 | 7/174 (0.91/h) | 12/88 |
| `t4_v852_t3_q8_0` | `audit_clock_skew_tol_1_5s` | `suppress_w1_w5_sustained_10pkt_50pct` | 8,795/17/245/6,514 | 72.92% | 57.45% | 6.49% | 0.132 | 5/174 (0.65/h) | 12/88 |
| `t4_v852_t3_q8_0` | `audit_clock_skew_tol_1_5s` | `causal_proto_rate_soc_v2` | 15,309/5/257/0 | 99.98% | 100.00% | 1.91% | 0.990 | 3/174 (0.39/h) | 2/88 |
| `t4_v852_t3_q8_0` | `audit_clock_skew_tol_1_5s` | `causal_proto_rate_soc_v2_online` | 15,309/124/138/0 | 99.60% | 100.00% | 47.33% | 0.723 | 106/174 (13.82/h) | 18/88 |
| `t4_v852_t3_fp32` | `locked_tol_0_25s` | `any_alert_raw` | 15,175/395/1/0 | 98.72% | 100.00% | 99.75% | 0.050 | 174/174 (22.69/h) | 221/222 |
| `t4_v852_t3_fp32` | `locked_tol_0_25s` | `majority_vote_raw` | 15,175/250/146/0 | 99.18% | 100.00% | 63.13% | 0.602 | 47/174 (6.13/h) | 203/222 |
| `t4_v852_t3_fp32` | `locked_tol_0_25s` | `suppress_w1_w5_sustained_5pkt_50pct` | 15,174/150/246/1 | 99.50% | 99.99% | 37.88% | 0.783 | 6/174 (0.78/h) | 144/222 |
| `t4_v852_t3_fp32` | `locked_tol_0_25s` | `suppress_w1_w5_sustained_10pkt_50pct` | 8,795/15/381/6,380 | 73.34% | 57.96% | 3.79% | 0.172 | 5/174 (0.65/h) | 10/222 |
| `t4_v852_t3_fp32` | `locked_tol_0_25s` | `causal_proto_rate_soc_v2` | 15,175/139/257/0 | 99.54% | 100.00% | 35.10% | 0.802 | 3/174 (0.39/h) | 136/222 |
| `t4_v852_t3_fp32` | `locked_tol_0_25s` | `causal_proto_rate_soc_v2_online` | 15,175/258/138/0 | 99.16% | 100.00% | 65.15% | 0.585 | 106/174 (13.82/h) | 152/222 |
| `t4_v852_t3_fp32` | `audit_clock_skew_tol_1_5s` | `any_alert_raw` | 15,309/261/1/0 | 99.15% | 100.00% | 99.62% | 0.061 | 174/174 (22.69/h) | 87/88 |
| `t4_v852_t3_fp32` | `audit_clock_skew_tol_1_5s` | `majority_vote_raw` | 15,309/116/146/0 | 99.62% | 100.00% | 44.27% | 0.744 | 47/174 (6.13/h) | 69/88 |
| `t4_v852_t3_fp32` | `audit_clock_skew_tol_1_5s` | `suppress_w1_w5_sustained_5pkt_50pct` | 15,308/16/246/1 | 99.94% | 99.99% | 6.11% | 0.966 | 6/174 (0.78/h) | 10/88 |
| `t4_v852_t3_fp32` | `audit_clock_skew_tol_1_5s` | `suppress_w1_w5_sustained_10pkt_50pct` | 8,795/15/247/6,514 | 72.93% | 57.45% | 5.73% | 0.134 | 5/174 (0.65/h) | 10/88 |
| `t4_v852_t3_fp32` | `audit_clock_skew_tol_1_5s` | `causal_proto_rate_soc_v2` | 15,309/5/257/0 | 99.98% | 100.00% | 1.91% | 0.990 | 3/174 (0.39/h) | 2/88 |
| `t4_v852_t3_fp32` | `audit_clock_skew_tol_1_5s` | `causal_proto_rate_soc_v2_online` | 15,309/124/138/0 | 99.60% | 100.00% | 47.33% | 0.723 | 106/174 (13.82/h) | 18/88 |
| `t4_v853_q8_0` | `locked_tol_0_25s` | `any_alert_raw` | 15,175/395/1/0 | 98.72% | 100.00% | 99.75% | 0.050 | 174/174 (22.69/h) | 221/222 |
| `t4_v853_q8_0` | `locked_tol_0_25s` | `majority_vote_raw` | 15,175/253/143/0 | 99.17% | 100.00% | 63.89% | 0.596 | 48/174 (6.26/h) | 205/222 |
| `t4_v853_q8_0` | `locked_tol_0_25s` | `suppress_w1_w5_sustained_5pkt_50pct` | 15,174/154/242/1 | 99.49% | 99.99% | 38.89% | 0.776 | 8/174 (1.04/h) | 146/222 |
| `t4_v853_q8_0` | `locked_tol_0_25s` | `suppress_w1_w5_sustained_10pkt_50pct` | 8,792/17/379/6,383 | 73.32% | 57.94% | 4.29% | 0.170 | 5/174 (0.65/h) | 12/222 |
| `t4_v853_q8_0` | `locked_tol_0_25s` | `causal_proto_rate_soc_v2` | 15,175/139/257/0 | 99.54% | 100.00% | 35.10% | 0.802 | 3/174 (0.39/h) | 136/222 |
| `t4_v853_q8_0` | `locked_tol_0_25s` | `causal_proto_rate_soc_v2_online` | 15,175/227/169/0 | 99.26% | 100.00% | 57.32% | 0.648 | 78/174 (10.17/h) | 149/222 |
| `t4_v853_q8_0` | `audit_clock_skew_tol_1_5s` | `any_alert_raw` | 15,309/261/1/0 | 99.15% | 100.00% | 99.62% | 0.061 | 174/174 (22.69/h) | 87/88 |
| `t4_v853_q8_0` | `audit_clock_skew_tol_1_5s` | `majority_vote_raw` | 15,309/119/143/0 | 99.61% | 100.00% | 45.42% | 0.736 | 48/174 (6.26/h) | 71/88 |
| `t4_v853_q8_0` | `audit_clock_skew_tol_1_5s` | `suppress_w1_w5_sustained_5pkt_50pct` | 15,308/20/242/1 | 99.93% | 99.99% | 7.63% | 0.958 | 8/174 (1.04/h) | 12/88 |
| `t4_v853_q8_0` | `audit_clock_skew_tol_1_5s` | `suppress_w1_w5_sustained_10pkt_50pct` | 8,792/17/245/6,517 | 72.91% | 57.43% | 6.49% | 0.132 | 5/174 (0.65/h) | 12/88 |
| `t4_v853_q8_0` | `audit_clock_skew_tol_1_5s` | `causal_proto_rate_soc_v2` | 15,309/5/257/0 | 99.98% | 100.00% | 1.91% | 0.990 | 3/174 (0.39/h) | 2/88 |
| `t4_v853_q8_0` | `audit_clock_skew_tol_1_5s` | `causal_proto_rate_soc_v2_online` | 15,309/93/169/0 | 99.70% | 100.00% | 35.50% | 0.801 | 78/174 (10.17/h) | 15/88 |
| `exp12b_v853_q8_0` | `locked_tol_2_0s` | `any_alert_raw` | 6,177/72/1/0 | 99.42% | 100.00% | 98.63% | 0.116 | — | — |
| `exp12b_v853_q8_0` | `locked_tol_2_0s` | `majority_vote_raw` | 6,177/56/17/0 | 99.55% | 100.00% | 76.71% | 0.480 | — | — |
| `exp12b_v853_q8_0` | `locked_tol_2_0s` | `suppress_w1_w5_sustained_5pkt_50pct` | 5,321/6/67/856 | 92.51% | 86.14% | 8.22% | 0.236 | — | — |
| `exp12b_v853_q8_0` | `locked_tol_2_0s` | `suppress_w1_w5_sustained_10pkt_50pct` | 316/6/67/5,861 | 9.72% | 5.12% | 8.22% | -0.015 | — | — |
| `exp12b_v853_q8_0` | `locked_tol_2_0s` | `causal_proto_rate_soc_v2` | 6,177/0/73/0 | 100.00% | 100.00% | 0.00% | 1.000 | — | — |
| `exp12b_v853_q8_0` | `locked_tol_2_0s` | `causal_proto_rate_soc_v2_online` | 6,177/0/73/0 | 100.00% | 100.00% | 0.00% | 1.000 | — | — |
| `exp12b_v853_fp32` | `locked_tol_2_0s` | `any_alert_raw` | 6,177/72/1/0 | 99.42% | 100.00% | 98.63% | 0.116 | — | — |
| `exp12b_v853_fp32` | `locked_tol_2_0s` | `majority_vote_raw` | 6,177/54/19/0 | 99.56% | 100.00% | 73.97% | 0.508 | — | — |
| `exp12b_v853_fp32` | `locked_tol_2_0s` | `suppress_w1_w5_sustained_5pkt_50pct` | 5,321/4/69/856 | 92.52% | 86.14% | 5.48% | 0.244 | — | — |
| `exp12b_v853_fp32` | `locked_tol_2_0s` | `suppress_w1_w5_sustained_10pkt_50pct` | 316/4/69/5,861 | 9.73% | 5.12% | 5.48% | -0.002 | — | — |
| `exp12b_v853_fp32` | `locked_tol_2_0s` | `causal_proto_rate_soc_v2` | 6,177/0/73/0 | 100.00% | 100.00% | 0.00% | 1.000 | — | — |
| `exp12b_v853_fp32` | `locked_tol_2_0s` | `causal_proto_rate_soc_v2_online` | 6,177/0/73/0 | 100.00% | 100.00% | 0.00% | 1.000 | — | — |
| `4ds_mqtt_ids2020_260k_q8_0` | `official_4ds` | `any_alert_raw` | 15,877/1,901/8,748/0 | 94.35% | 100.00% | 17.85% | 0.857 | — | — |
| `4ds_mqtt_ids2020_260k_q8_0` | `official_4ds` | `majority_vote_raw` | 15,877/1,404/9,245/0 | 95.77% | 100.00% | 13.18% | 0.893 | — | — |
| `4ds_mqtt_ids2020_260k_q8_0` | `official_4ds` | `suppress_w1_w5_sustained_5pkt_50pct` | 6,529/112/10,537/9,348 | 57.99% | 41.12% | 1.05% | 0.453 | — | — |
| `4ds_mqtt_ids2020_260k_q8_0` | `official_4ds` | `suppress_w1_w5_sustained_10pkt_50pct` | 5,779/20/10,629/10,098 | 53.32% | 36.40% | 0.19% | 0.429 | — | — |
| `4ds_mqtt_ids2020_260k_q8_0` | `official_4ds` | `causal_proto_rate_soc_v2` | 6,529/19/10,630/9,348 | 58.23% | 41.12% | 0.18% | 0.465 | — | — |
| `4ds_mqtt_ids2020_260k_q8_0` | `official_4ds` | `causal_proto_rate_soc_v2_online` | 6,529/21/10,628/9,348 | 58.22% | 41.12% | 0.20% | 0.465 | — | — |
| `4ds_gothx_v1_q8_0` | `official_4ds` | `any_alert_raw` | 41/732/11,900/23 | 9.80% | 64.06% | 5.79% | 0.173 | — | — |
| `4ds_gothx_v1_q8_0` | `official_4ds` | `majority_vote_raw` | 41/446/12,186/23 | 14.88% | 64.06% | 3.53% | 0.223 | — | — |
| `4ds_gothx_v1_q8_0` | `official_4ds` | `suppress_w1_w5_sustained_5pkt_50pct` | 40/21/12,611/24 | 64.00% | 62.50% | 0.17% | 0.638 | — | — |
| `4ds_gothx_v1_q8_0` | `official_4ds` | `suppress_w1_w5_sustained_10pkt_50pct` | 38/20/12,612/26 | 62.30% | 59.38% | 0.16% | 0.622 | — | — |
| `4ds_gothx_v1_q8_0` | `official_4ds` | `causal_proto_rate_soc_v2` | 40/21/12,611/24 | 64.00% | 62.50% | 0.17% | 0.638 | — | — |
| `4ds_gothx_v1_q8_0` | `official_4ds` | `causal_proto_rate_soc_v2_online` | 40/22/12,610/24 | 63.49% | 62.50% | 0.17% | 0.633 | — | — |
| `4ds_mqttset_q8_0` | `official_4ds` | `any_alert_raw` | 3,372/10/0/0 | 99.85% | 100.00% | 100.00% | 0.000 | — | — |
| `4ds_mqttset_q8_0` | `official_4ds` | `majority_vote_raw` | 3,371/0/10/1 | 99.99% | 99.97% | 0.00% | 0.953 | — | — |
| `4ds_mqttset_q8_0` | `official_4ds` | `suppress_w1_w5_sustained_5pkt_50pct` | 3,330/0/10/42 | 99.37% | 98.75% | 0.00% | 0.436 | — | — |
| `4ds_mqttset_q8_0` | `official_4ds` | `suppress_w1_w5_sustained_10pkt_50pct` | 2,265/0/10/1,107 | 80.36% | 67.17% | 0.00% | 0.078 | — | — |
| `4ds_mqttset_q8_0` | `official_4ds` | `causal_proto_rate_soc_v2` | 3,371/0/10/1 | 99.99% | 99.97% | 0.00% | 0.953 | — | — |
| `4ds_mqttset_q8_0` | `official_4ds` | `causal_proto_rate_soc_v2_online` | 3,372/0/10/0 | 100.00% | 100.00% | 0.00% | 1.000 | — | — |
| `4ds_edge_q8_0` | `official_4ds` | `any_alert_raw` | 132,397/58/6,079/1 | 99.98% | 100.00% | 0.95% | 0.995 | — | — |
| `4ds_edge_q8_0` | `official_4ds` | `majority_vote_raw` | 132,394/39/6,098/4 | 99.98% | 100.00% | 0.64% | 0.996 | — | — |
| `4ds_edge_q8_0` | `official_4ds` | `suppress_w1_w5_sustained_5pkt_50pct` | 3,020/20/6,117/129,378 | 4.46% | 2.28% | 0.33% | 0.027 | — | — |
| `4ds_edge_q8_0` | `official_4ds` | `suppress_w1_w5_sustained_10pkt_50pct` | 1,578/14/6,123/130,820 | 2.36% | 1.19% | 0.23% | 0.019 | — | — |
| `4ds_edge_q8_0` | `official_4ds` | `causal_proto_rate_soc_v2` | 3,020/10/6,127/129,378 | 4.46% | 2.28% | 0.16% | 0.030 | — | — |
| `4ds_edge_q8_0` | `official_4ds` | `causal_proto_rate_soc_v2_online` | 3,020/13/6,124/129,378 | 4.46% | 2.28% | 0.21% | 0.029 | — | — |
