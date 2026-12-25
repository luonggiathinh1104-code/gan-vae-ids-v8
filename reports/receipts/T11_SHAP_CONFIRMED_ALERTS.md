# T11 Đối chứng SHAP trên 1,000 cảnh báo xác nhận (`run_v8_edge.py` / Vector Runtime chính xác)

- **Thời điểm:** `2026-12-25T10:08:15.186408+00:00` | **Tổng mẫu:** `1,000` (`TP=900`, `FP=100`)
- **Runtime vector parity:** `1,000/1,000` (`mismatched=0`, `max_abs_diff=0.0`)
- **T6 (`run_v8_edge.py`) alert-count parity:** `all_exact_match=True`
- **Đối tượng giải thích:** VAE source reconstruction MSE only (does not include Mahalanobis, 1-NN, Early-Exit, AT, or protocol/session guard rules).

| Nhóm | N | Top-3 / Top-5 | Spearman r | Signed Ratio (MSE / SHAP) | Clamped Ratio (MSE / SHAP) | Speedup (attr only) |
|---|---:|---:|---:|---:|---:|---:|
| Overall (1,000 unweighted) | 1,000 | 47.90% / 49.82% | 0.4754 | 27.02× / 24.92× | 16.88× / 15.61× | 58.4× |
| Weighted Pop. (8 strata) | 1,000 | 47.67% / 50.49% | 0.4817 | 26.97× / 24.96× | 16.33× / 15.17× | 58.4× |
| TP only (unweighted) | 900 | 49.19% / 50.44% | 0.4793 | 26.16× / 24.15× | 16.69× / 15.44× | 58.3× |
| FP only (unweighted) | 100 | 36.33% / 44.20% | 0.4405 | -8.96× / -7.28× | 188.57× / 165.95× | 59.3× |
| DS: mqtt_ids2020_260k (unweighted) | 250 | 42.40% / 47.12% | 0.4837 | -5.55× / -5.66× | 29.94× / 27.93× | 57.1× |
| DS: gothx_v1 (unweighted) | 250 | 54.13% / 49.60% | 0.4694 | 19.93× / 18.82× | 13.87× / 13.12× | 58.8× |
| DS: mqttset (unweighted) | 250 | 51.47% / 50.48% | 0.4631 | 73.24× / 63.32× | 37.84× / 32.76× | 57.2× |
| DS: edge (unweighted) | 250 | 43.60% / 52.08% | 0.4855 | -3.29× / -2.63× | 12.05× / 13.19× | 60.5× |
