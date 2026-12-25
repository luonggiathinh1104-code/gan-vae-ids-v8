# T11 Đối chứng SHAP trên 1,000 cảnh báo thật (`operational_attack == 1`, `TP` vs `FP`)

- **Thời điểm:** `2026-12-25T09:50:46.422342+00:00` | **Tổng mẫu:** `1,000` (`TP=900`, `FP=100`)
- **Lưu ý phạm vi:** Tốc độ (`speedup_attribution_only`) chỉ đo riêng bước tính đóng góp MSE vs Monte-Carlo Shapley (`n_perms=12`), KHÔNG suy rộng sang toàn bộ IDS.

| Nhóm | N | Top-3 Overlap | Top-5 Overlap | Spearman r | Signed Ratio (MSE / SHAP) | Clamped Ratio (MSE / SHAP) | Speedup (attr only) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall (1,000) | 1,000 | 50.90% | 54.62% | 0.4932 | 18.99× / 18.15× | 14.69× / 14.07× | 61.3× |
| TP only | 900 | 53.00% | 56.36% | 0.5023 | 18.46× / 17.66× | 14.51× / 13.91× | 61.2× |
| FP only | 100 | 32.00% | 39.00% | 0.4118 | -8.47× / -7.16× | 1240.01× / 1101.27× | 62.3× |
| DS: mqtt_ids2020_260k | 250 | 40.40% | 47.92% | 0.4910 | -10.04× / -10.21× | 30.78× / 29.38× | 60.8× |
| DS: gothx_v1 | 250 | 57.60% | 57.60% | 0.5052 | 23.25× / 22.59× | 16.71× / 16.25× | 61.4× |
| DS: mqttset | 250 | 62.00% | 62.16% | 0.4904 | 12.16× / 11.19× | 11.7× / 10.78× | 61.8× |
| DS: edge | 250 | 43.60% | 50.80% | 0.4862 | -3.81× / -3.33× | 7.07× / 7.89× | 61.2× |
