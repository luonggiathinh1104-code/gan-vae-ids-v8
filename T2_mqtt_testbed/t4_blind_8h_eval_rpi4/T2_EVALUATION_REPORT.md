# Báo cáo Đánh giá Mù T2 (Pre-Locked Testbed)

- **Thời điểm:** `2026-12-19T09:52:39.693864+00:00`
- **LOCK.json đã xác thực:** `True` (`1,237,447` gói, `15,571` flows)
- **Lệnh cấu hình:** `ort_threads=1`, `realtime_profile=False`, `adaptive_behavior=True`, `continuous_stream=True`

## 1. Tổng hợp Toàn tập T2 (Cùng codebase ONNX)

| Biến thể | ONNX Bytes | Tổng gói | TP | FP | TN | FN | Precision | Recall | F1 | FPR | EE% | Thời gian (s) | Tốc độ (pkt/s) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `int8_ptq_mixed` | 66143 | 1,237,447 | 697,976 | 22,940 | 516,302 | 229 | 96.818% | 99.967% | 98.367% | 4.254% | 73.909% | 1482.70 | 834.59 | 228.41 |
| `fp32` | 186709 | 1,237,447 | 697,976 | 11,584 | 527,658 | 229 | 98.367% | 99.967% | 99.161% | 2.148% | 74.164% | 1476.18 | 838.28 | 228.37 |

## 2. Đối chứng Pha Benign nền & Pha Tấn công hỗn hợp

| Biến thể | Benign Phase FPR (FP / TN+FP) | Attack-Mix Recall | Attack-Mix FPR | Warmup Windows | Ref Updates | Rollbacks |
|---|---:|---:|---:|---:|---:|---:|
| `int8_ptq_mixed` | 3.976% (20,663 / 519,698) | 99.967% | 11.651% | 5 | 35 | 0 |
| `fp32` | 1.857% (9,652 / 519,698) | 99.967% | 9.885% | 5 | 35 | 0 |

## 3. Recall theo từng kịch bản trong 8 loại tấn công

| Kịch bản | `int8_ptq_mixed` Recall (TP / TP+FN) | `fp32` Recall (TP / TP+FN) |
|---|---:|---:|
| `connect_flood` | 99.903% (62,919 / 62,980) | 99.903% (62,919 / 62,980) |
| `mqtt_bruteforce` | 99.936% (40,405 / 40,431) | 99.936% (40,405 / 40,431) |
| `mqtt_malformed_fuzz` | 100.000% (46,816 / 46,816) | 100.000% (46,816 / 46,816) |
| `publish_flood` | 100.000% (92,498 / 92,498) | 100.000% (92,498 / 92,498) |
| `slowite_dos` | 99.919% (8,602 / 8,609) | 99.919% (8,602 / 8,609) |
| `subscribe_wildcard` | 99.803% (68,348 / 68,483) | 99.803% (68,348 / 68,483) |
| `tcp_syn_flood` | 100.000% (8,799 / 8,799) | 100.000% (8,799 / 8,799) |
| `udp_flood_portscan` | 100.000% (369,589 / 369,589) | 100.000% (369,589 / 369,589) |

## 4. Ổn định FPR theo từng file/giờ Benign

*(Hiển thị cho `int8_ptq_mixed`)*

| File | Role | Packets | FP | TP | FN | FPR | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| `benign_20261218_231915.pcap` | `benign` | 67,853 | 5,196 | 0 | 0 | 7.658% | N/A |
| `benign_20261219_001915.pcap` | `benign` | 67,522 | 2,357 | 0 | 0 | 3.491% | N/A |
| `benign_20261219_011915.pcap` | `benign` | 67,439 | 2,212 | 0 | 0 | 3.280% | N/A |
| `benign_20261219_021915.pcap` | `benign` | 67,888 | 2,213 | 0 | 0 | 3.260% | N/A |
| `benign_20261219_031915.pcap` | `benign` | 68,031 | 2,268 | 0 | 0 | 3.334% | N/A |
| `benign_20261219_041915.pcap` | `benign` | 67,662 | 2,328 | 0 | 0 | 3.441% | N/A |
| `benign_20261219_051915.pcap` | `benign` | 67,473 | 2,424 | 0 | 0 | 3.592% | N/A |
| `benign_20261219_061915.pcap` | `benign` | 45,830 | 1,665 | 0 | 0 | 3.633% | N/A |
| `attack_session.pcap` | `attack_mix` | 717,749 | 2,277 | 697,976 | 229 | 11.651% | 99.967% |
