# P1.4 — Phân tích Chuyên sâu Isolation Forest v2 Ngoài Miền (OOD)

- **Thời điểm (UTC):** `2026-12-27T05:04:10Z`
- **Mô hình:** `t4_baselines/models_v2/isolation_forest.joblib` (`offset_=-0.709721`, `threshold=0.0000`, `alpha=0.01`, benign-only Edge)

## 1. Phân bố điểm & trần ngưỡng tĩnh (Oracle Post-Hoc Ceiling)

| Dataset | Edge-thr F1 | Edge-thr FPR | Benign p50 | Attack p50 | Cohen d | ROC-AUC | PR-AUC | Oracle Best F1 (FPR) | Oracle F1 @ FPR≤5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `edge` | 68.46% | 3.81% | -0.2859 | +0.0082 | +3.277 | 0.9680 | 0.9530 | 95.11% (10.28%) | 82.28% (4.33%) |
| `mqtt_ids2020_260k` | 4.62% | 9.54% | -0.1416 | -0.0991 | +0.144 | 0.5677 | 0.4987 | 61.43% (100.00%) | 0.00% (0.98%) |
| `gothx_v1` | 0.16% | 27.11% | -0.1408 | -0.0422 | +1.119 | 0.7107 | 0.4160 | 74.28% (33.43%) | 0.06% (0.54%) |
| `mqttset` | 0.00% | 0.00% | -0.0901 | -0.0821 | +0.075 | 0.6389 | 0.6875 | 69.62% (0.33%) | 69.62% (0.33%) |
| `t4_blind_8h` | 68.14% | 3.15% | -0.0736 | +0.0300 | +0.481 | 0.6716 | 0.8178 | 72.14% (100.00%) | 68.99% (0.60%) |

## 2. Phân rã 8 loại tấn công trên `t4_blind_8h`

| Loại tấn công | Số gói | Bắt được | Recall | Score p50 | Score p95 | So với Benign p50 |
|---|---:|---:|---:|---:|---:|---:|
| `connect_flood` | 62,980 | 0 | 0.0000% | -0.1829 | -0.0611 | -0.1093 |
| `mqtt_bruteforce` | 40,431 | 0 | 0.0000% | -0.1742 | -0.0442 | -0.1006 |
| `mqtt_malformed_fuzz` | 46,816 | 0 | 0.0000% | -0.1338 | -0.0863 | -0.0603 |
| `publish_flood` | 92,498 | 0 | 0.0000% | -0.0363 | -0.0324 | +0.0372 |
| `slowite_dos` | 8,609 | 0 | 0.0000% | -0.1719 | -0.0117 | -0.0984 |
| `subscribe_wildcard` | 68,483 | 2 | 0.0029% | -0.1104 | -0.0370 | -0.0368 |
| `tcp_syn_flood` | 8,799 | 0 | 0.0000% | -0.0443 | -0.0238 | +0.0292 |
| `udp_flood_portscan` | 369,589 | 369,589 | 100.0000% | +0.0348 | +0.0440 | +0.1084 |

## 3. Top 5 đặc trưng dịch chuyển mạnh nhất giữa Benign Edge và Benign OOD (`|Δμ|` trong không gian chuẩn hóa)

- **`mqtt_ids2020_260k`:** `canonical.frame.len` (2.71σ), `flow.payload_max` (2.51σ), `canonical.ip.len` (2.07σ), `flow.payload_mean` (1.78σ), `flow.payload_std` (1.60σ)
- **`gothx_v1`:** `canonical.frame.len` (1.46σ), `service.dns` (1.32σ), `protocol.udp` (1.27σ), `flow.finrst_fraction` (1.26σ), `udp.payload_len` (1.23σ)
- **`mqttset`:** `flow.mqtt_publish_count` (18.66σ), `flow.mqtt_message_count` (6.58σ), `flow.unique_windows` (3.82σ), `flow.finrst_fraction` (2.73σ), `flow.mqtt_connect_count` (2.72σ)
- **`t4_blind_8h`:** `flow.mqtt_publish_count` (12.02σ), `flow.mqtt_message_count` (4.55σ), `flow.unique_windows` (3.81σ), `flow.payload_std` (3.37σ), `flow.payload_mean` (3.27σ)
