# Round-2 Scientific Diagnostics Report (Group B)

- **Created UTC:** `2026-12-23T09:23:02.342424+00:00`
- **Wall time:** `621.67s` | **t4_blind_8h:** `1,237,447` packets (LOCK verified)

## B1. Q8_0 vs FP32 Flip Diagnosis & Exit-1/2/3 Denominators
- Benign flips (`FP32=0 -> Q8_0=1`): **`11,376`** | Reverse (`FP32=1 -> Q8_0=0`): **`3`** | Net ΔFP: **`+11,373`**
- Exit transitions: `{'FP32_E2->Q8_E3': 11371, 'FP32_E3->Q8_E3': 5}`
- Top source IPs: `{'192.168.1.106': 5686, '192.168.1.188': 5679, '0.0.0.0': 6, '127.0.0.1': 5}`
- Top packet types: `{'UDP': 11371, 'MQTT_PUBACK': 5}`
- `int8_w8a32_qat` (`no_eefp`, 53.50 KB): `F1=98.328%`, `FPR=4.360%`

## B3. Pre-Guard (`observe_neural_at`) vs Post-Guard AUC (6 decimals)
| Variant | PR-AUC | ROC-AUC |
|---|---:|---:|
| V8.5.2+T3 Q8_0 pre-guard | 0.972970 | 0.975348 |
| V8.5.2+T3 FP32 pre-guard | 0.973059 | 0.975825 |
| V8.5.3 Q8_0 pre-guard | 0.984566 | 0.981664 |
| V8.5.2+T3 Q8_0 post-guard | 0.984477 | 0.989340 |
| V8.5.2+T3 FP32 post-guard | 0.984500 | 0.989388 |

## B2. Active `anchor_state` Poisoning & V8.5.3 `<2%` Stealth Test
- High-rate poisoning (`35%/50%`): `AT_protected == AT_unprotected` -> **`True`**
- Direct `apply_anti_ratchet_cuts()` step-8 inflation: protected=`5.9605x` vs unprotected=`42.9497x`
- Direct `apply_anti_ratchet_cuts()` step-8 collapse: protected=`0.95x` vs unprotected=`0.0576x`

## B4. Exp 1.2b `time_tolerance` Sensitivity
| Tolerance | Benign | Attack | F1 | Recall | FPR | MCC |
|---|---:|---:|---:|---:|---:|---:|
| tol_0.9s | 14,471 | 164,364 | 99.685% | 99.954% | 6.648% | 0.9604 |
| tol_1.0s | 14,471 | 164,364 | 99.685% | 99.954% | 6.648% | 0.9604 |
| tol_1.5s | 14,471 | 164,364 | 99.685% | 99.954% | 6.648% | 0.9604 |
| tol_2.0s | 14,471 | 164,364 | 99.685% | 99.954% | 6.648% | 0.9604 |

## B5. SOC 5-Tuple Flow Alert Aggregation (`t4_blind_8h`, `15,571` flows)
| Variant | Rule | Flow F1 | Flow Rec | Flow FPR | Benign FP | False Alerts/h |
|---|---|---:|---:|---:|---:|---:|
| v852_t3_q8_0 | any_alert_raw | 98.72% | 100.00% | 99.75% | 174 | 22.69 |
| v852_t3_q8_0 | majority_vote_raw | 99.17% | 100.00% | 63.89% | 48 | 6.26 |
| v852_t3_q8_0 | suppress_w1_w5_majority | 99.17% | 100.00% | 63.89% | 48 | 6.26 |
| v852_t3_q8_0 | suppress_w1_w5_sustained_5pkt_50pct | 99.50% | 99.99% | 38.64% | 7 | 0.91 |
| v852_t3_q8_0 | suppress_w1_w5_sustained_10pkt_50pct | 73.33% | 57.96% | 4.29% | 5 | 0.65 |
| v852_t3_fp32 | any_alert_raw | 98.72% | 100.00% | 99.75% | 174 | 22.69 |
| v852_t3_fp32 | majority_vote_raw | 99.18% | 100.00% | 63.13% | 47 | 6.13 |
| v852_t3_fp32 | suppress_w1_w5_majority | 99.18% | 100.00% | 63.13% | 47 | 6.13 |
| v852_t3_fp32 | suppress_w1_w5_sustained_5pkt_50pct | 99.50% | 99.99% | 37.88% | 6 | 0.78 |
| v852_t3_fp32 | suppress_w1_w5_sustained_10pkt_50pct | 73.34% | 57.96% | 3.79% | 5 | 0.65 |
| v853_q8_0 | any_alert_raw | 98.72% | 100.00% | 99.75% | 174 | 22.69 |
| v853_q8_0 | majority_vote_raw | 99.17% | 100.00% | 63.89% | 48 | 6.26 |
| v853_q8_0 | suppress_w1_w5_majority | 99.17% | 100.00% | 63.89% | 48 | 6.26 |
| v853_q8_0 | suppress_w1_w5_sustained_5pkt_50pct | 99.49% | 99.99% | 38.89% | 8 | 1.04 |
| v853_q8_0 | suppress_w1_w5_sustained_10pkt_50pct | 73.32% | 57.94% | 4.29% | 5 | 0.65 |
