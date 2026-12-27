# Raspberry Pi 4 — `V8.5.3 FP32 Pure-AI` (Mặc Định Mới, `0` Luật Phát Hiện Tấn Công)

- **Thời điểm (UTC):** `2026-12-27T13:10:57Z` | **Host:** `Ras4 (aarch64)`
- **Cấu hình:** `fp32`, `ort_threads=1`, `512/10s`, `--at-v2`, `--continuous-stream` *(KHÔNG `--legacy-attack-rules`)*

| Dataset | TP/FP/TN/FN | F1 | Recall | FPR | MCC | MacRec(8) | EE_eng | Decoder | pkt/s | Wall (s) | RSS MB | Temp°C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `t3_blind` | 900,858/6,680/108,129/53,800 | 96.752% | 94.364% | 5.818% | 0.7647 | 77.42% | 36.68% | 73,333 | 989.1 | 1081.25 | 246.38 | 41.3→44.8 |
| `t4_blind_8h` | 649,739/8,532/530,710/48,466 | 95.798% | 93.058% | 1.582% | 0.9090 | 76.73% | 40.93% | 146,761 | 930.1 | 1330.46 | 244.63 | 39.9→45.2 |
