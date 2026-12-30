# Việc 2 — Kết quả Ablation A–G (`t4_blind_8h` và `Exp 1.3`)

- **Thời điểm (UTC):** `2026-12-28T14:29:27Z` | **Host:** `ThinhLuong (AMD64)`
- **Lệnh chuẩn:** `run_v8_edge.py --precision fp32 --ort-threads 1 --conformal-eefp --adaptive-behavior --at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0 --disable-early-exit --at-gate <on|off> --channels <all|neural|nn>`
- **Mốc kiểm tra bắt buộc A trên `t4_blind_8h`:** `PASS` (khớp dòng `no_ee` Bảng 7.5c: `655,099 / 8,532 / 530,710 / 43,106`, `F1=96.208%`, `FPR=1.582%`, `MCC=0.9172`).

## Bảng A–G — `t4_blind_8h`

| Cấu hình | TP | FP | TN | FN | MCC | Macro-recall | F1 | FPR | RefUpd | Rollback | Decoder |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Có rule chọn gói, đủ ba kênh | 655,099 | 8,532 | 530,710 | 43,106 | 0.9172 | 84.14% | 96.208% | 1.582% | 137 | 1 | 180,561 |
| B. Có rule chọn gói, chỉ kênh neural | 603,538 | 8,412 | 530,830 | 94,667 | 0.8418 | 58.71% | 92.132% | 1.560% | 137 | 1 | 180,561 |
| C. Có rule chọn gói, chỉ kênh nn | 544,157 | 4,089 | 535,153 | 154,048 | 0.7704 | 64.31% | 87.313% | 0.758% | 136 | 1 | 180,561 |
| D. Tắt rule chọn gói, đủ ba kênh | 516,361 | 8,195 | 531,047 | 181,844 | 0.7268 | 38.31% | 84.458% | 1.520% | 159 | 1 | 180,561 |
| E. Tắt rule chọn gói, chỉ kênh neural | 507,112 | 8,048 | 531,194 | 191,093 | 0.7156 | 36.47% | 83.588% | 1.492% | 158 | 1 | 180,561 |
| F. Tắt rule chọn gói, chỉ kênh nn | 391,613 | 3,517 | 535,725 | 306,592 | 0.5896 | 24.86% | 71.636% | 0.652% | 170 | 1 | 180,561 |
| G. Chỉ rule: báo mọi gói ngoài nhóm AT | 698,205 | 19,698 | 519,544 | 0 | 0.9680 | 100.00% | 98.609% | 3.653% | — | — | — |
| Báo tấn công tất cả (Always-Attack) | 698,205 | 539,242 | 0 | 0 | N/A (0.0000) | 100.00% | 72.142% | 100.000% | — | — | — |

### Recall theo từng kịch bản tấn công — `t4_blind_8h`

| Kịch bản | Gói | A | B | C | D | E | F | G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `connect_flood` | 62,980 | 67.08% | 23.27% | 66.55% | 1.24% | 1.05% | 0.64% | 100.00% |
| `mqtt_bruteforce` | 40,431 | 56.30% | 26.84% | 55.60% | 12.85% | 12.81% | 12.00% | 100.00% |
| `mqtt_malformed_fuzz` | 46,816 | 99.78% | 99.21% | 57.12% | 68.67% | 65.45% | 24.89% | 100.00% |
| `publish_flood` | 92,498 | 100.00% | 100.00% | 99.44% | 100.00% | 100.00% | 71.36% | 100.00% |
| `slowite_dos` | 8,609 | 50.41% | 20.10% | 50.01% | 0.19% | 0.00% | 0.00% | 100.00% |
| `subscribe_wildcard` | 68,483 | 99.52% | 98.77% | 66.56% | 23.55% | 12.48% | 0.20% | 100.00% |
| `tcp_syn_flood` | 8,799 | 100.00% | 1.48% | 35.82% | 0.00% | 0.00% | 6.48% | 100.00% |
| `udp_flood_portscan` | 369,589 | 100.00% | 100.00% | 83.34% | 100.00% | 100.00% | 83.34% | 100.00% |

### Phân bố `scorer` — `t4_blind_8h`

| Scorer | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| `diversity_full_normal` | 11,369 | 11,369 | 11,369 | 11,369 | 11,369 | 11,369 |
| `midstream_reference` | 3,514 | 3,514 | 3,473 | 3,473 | 3,473 | 3,473 |
| `mqtt_protocol_target_reference` | 519,544 | 519,544 | 519,585 | 805,507 | 778,269 | 786,071 |
| `physical_reference` | 142,838 | 188,465 | 251,482 | 25,688 | 52,656 | 122,683 |
| `unverified_source_union` | 560,182 | 514,555 | 451,538 | 391,410 | 391,680 | 313,851 |

## Bảng A–G — `exp_1_3`

| Cấu hình | TP | FP | TN | FN | MCC | Macro-recall | F1 | FPR | RefUpd | Rollback | Decoder |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Có rule chọn gói, đủ ba kênh | 161,142 | 2,423 | 20,232 | 11,086 | 0.7232 | 76.16% | 95.977% | 10.695% | 24 | 2 | 13,643 |
| B. Có rule chọn gói, chỉ kênh neural | 150,850 | 2,323 | 20,332 | 21,378 | 0.6044 | 59.79% | 92.716% | 10.254% | 19 | 1 | 13,643 |
| C. Có rule chọn gói, chỉ kênh nn | 136,203 | 1,416 | 21,239 | 36,025 | 0.5125 | 64.58% | 87.916% | 6.250% | 23 | 2 | 13,643 |
| D. Tắt rule chọn gói, đủ ba kênh | 131,566 | 1,841 | 20,814 | 40,662 | 0.4709 | 39.23% | 86.094% | 8.126% | 34 | 2 | 13,643 |
| E. Tắt rule chọn gói, chỉ kênh neural | 125,228 | 1,792 | 20,863 | 47,000 | 0.4360 | 31.00% | 83.695% | 7.910% | 28 | 1 | 13,643 |
| F. Tắt rule chọn gói, chỉ kênh nn | 102,496 | 632 | 22,023 | 69,732 | 0.3642 | 27.60% | 74.446% | 2.790% | 35 | 2 | 13,643 |
| G. Chỉ rule: báo mọi gói ngoài nhóm AT | 172,228 | 1,955 | 20,700 | 0 | 0.9505 | 100.00% | 99.436% | 8.629% | — | — | — |
| Báo tấn công tất cả (Always-Attack) | 172,228 | 22,655 | 0 | 0 | N/A (0.0000) | 100.00% | 93.829% | 100.000% | — | — | — |

### Recall theo từng kịch bản tấn công — `exp_1_3`

| Kịch bản | Gói | A | B | C | D | E | F | G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `connect_flood` | 12,695 | 67.81% | 22.40% | 66.64% | 22.23% | 0.02% | 0.00% | 100.00% |
| `mqtt_bruteforce` | 9,045 | 55.73% | 21.30% | 55.56% | 33.24% | 12.32% | 11.11% | 100.00% |
| `mqtt_malformed_fuzz` | 10,437 | 99.81% | 98.63% | 58.49% | 44.47% | 30.79% | 25.50% | 100.00% |
| `publish_flood` | 27,273 | 100.00% | 100.00% | 99.67% | 100.00% | 100.00% | 74.07% | 100.00% |
| `slowite_dos` | 2,168 | 50.00% | 27.72% | 50.00% | 9.04% | 0.00% | 0.00% | 100.00% |
| `subscribe_wildcard` | 14,813 | 99.66% | 99.61% | 66.68% | 4.87% | 4.85% | 3.64% | 100.00% |
| `tcp_syn_flood` | 2,891 | 36.29% | 8.65% | 36.25% | 0.00% | 0.00% | 23.14% | 100.00% |
| `udp_flood_portscan` | 92,906 | 100.00% | 100.00% | 83.33% | 100.00% | 100.00% | 83.33% | 100.00% |

### Phân bố `scorer` — `exp_1_3`

| Scorer | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| `mqtt_protocol_target_reference` | 20,700 | 20,716 | 20,776 | 98,848 | 98,396 | 88,497 |
| `physical_reference` | 39,587 | 50,174 | 64,830 | 988 | 1,357 | 26,851 |
| `unverified_source_union` | 134,596 | 123,993 | 109,277 | 95,047 | 95,130 | 79,535 |

## Kết luận (≤10 dòng)

- Phạm vi: A–F chạy FP32 --disable-early-exit; nhánh DiversityExit vẫn chạy vae.decode khi early=False (t4 A có 11,369 gói diversity_full_normal; e13 A có 0), nên C/F là 'chỉ 1-NN trong bộ 3 kênh', chưa phải 0 neural.
- Đóng góp cổng chọn gói AT (A so D): t4 MCC 0.9172→0.7268 (Δ=-0.1904, MacRec 84.14%→38.31%); exp_1_3 MCC 0.7232→0.4709 (Δ=-0.2524).
- So neural vs 1-NN khi bật cổng (B so C): t4 MCC 0.8418 vs 0.7704 (Δ=+0.0714); exp_1_3 MCC 0.6044 vs 0.5125 (Δ=+0.0919).
- So neural vs 1-NN khi tắt cổng (E so F): t4 MCC 0.7156 vs 0.5896 (Δ=+0.1260); exp_1_3 MCC 0.4360 vs 0.3642 (Δ=+0.0717).
- Thêm 2 kênh neural vào 1-NN (A so C): t4 ΔMCC=+0.1468 (ΔFP=+4,443, ΔFN=-110,942); exp_1_3 ΔMCC=+0.2107.
- Thêm 1-NN vào 2 kênh neural (A so B): t4 ΔMCC=+0.0754 (ΔFP=+120, ΔFN=-51,561); exp_1_3 ΔMCC=+0.1189.
- Baseline G (báo mọi gói ngoài mqtt_protocol_target_reference của A): t4 MCC=0.9680 / MacRec=100.00% / FPR=3.653%; exp_1_3 MCC=0.9505 / FPR=8.629% (lưu ý G vẫn phụ thuộc gián tiếp lịch sử điểm nguồn để triển khai nhóm AT; trong A có 530/519,544 gói t4 và 567/20,700 gói exp_1_3 vẫn bị báo Attack).
- D–F mới tắt _collect_members/risk()/core_allowed(), còn giữ session_evidence, preserve_unverified_source_alerts, số khối/validation_tail AT, rollback và DiversityExit.

## 12 tệp `predictions.csv.gz`

| Tệp | Số dòng | Bytes | SHA-256 |
|---|---:|---:|---|
| `t4_blind_8h_A_predictions.csv.gz` | 1,237,447 | 3,164,273 | `d3aab3f8d58f46791f254dac40a5d9df30a0b0d572195ab62cdbbf5de4d272e1` |
| `t4_blind_8h_B_predictions.csv.gz` | 1,237,447 | 3,173,303 | `b0cbdd42db09fdc81728db4ea16cb5fa3260a0666d0eff02da54d1e2cf601170` |
| `t4_blind_8h_C_predictions.csv.gz` | 1,237,447 | 3,287,594 | `3c0a61439193a300b53c5571a153d3aa727de5ab7ffd216d937783e25262ebf4` |
| `t4_blind_8h_D_predictions.csv.gz` | 1,237,447 | 3,183,052 | `53003ba2b5acca69eb6aad73ca17ccf13ae6385c66c7bd21b197af94c3f6732f` |
| `t4_blind_8h_E_predictions.csv.gz` | 1,237,447 | 3,182,268 | `9f46d0f755881fbf896889cfc92e5da0e541a1f8fa324e7fbdf52c1e86c1b889` |
| `t4_blind_8h_F_predictions.csv.gz` | 1,237,447 | 3,290,336 | `0ffc73874ac9b4e1b422e651286a92c1324ad24aa7254de8241c60292e84a75b` |
| `exp_1_3_A_predictions.csv.gz` | 194,883 | 489,492 | `6942527c7a8dcd45913dc172472868847407931ec42cafacb820725ffc409066` |
| `exp_1_3_B_predictions.csv.gz` | 194,883 | 491,969 | `0147d5b3b932aa7209f66e976b409f8d153965ca68c27db632ed3f65fd107e0e` |
| `exp_1_3_C_predictions.csv.gz` | 194,883 | 519,894 | `8a8f4991ef502140d527f79facf464899d30f4bbdc9d0903b73d7099b5d501ad` |
| `exp_1_3_D_predictions.csv.gz` | 194,883 | 483,270 | `801eeedbd4c68f7d223198e2b4c7d5681f44bc50b207d7f02e1de99b92be0a29` |
| `exp_1_3_E_predictions.csv.gz` | 194,883 | 481,266 | `cb89fb9a9da01922b845a6b6cb569c084fc7f1fd6ff013c29725ae9d3ee2b70e` |
| `exp_1_3_F_predictions.csv.gz` | 194,883 | 517,776 | `964c316cde42e83a50cf8b4834eb152b1719f102c037d4992d9b668b50ffc979` |
