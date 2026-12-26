# Exp 1.3 Exit-3 False Positive Forensic Analysis

- **Created (UTC):** `2026-12-26T08:06:24Z`
- **Dataset:** `Exp 1.3` same-interface `wlan0` (`194,883` packets, `22,655` benign)

## `v853_fp32` (FP=2,507 / 22,655, FPR=11.066%)

- **Exit-3 share of all FPs:** `2,506 / 2,507` (`99.96%`)
- **Temporal split:** quiet_gap=`1,663` (FPR `8.598%`, `66.33%` of FPs) vs during_attack_burst=`844` (FPR `25.475%`)
- **Window-contamination split:** pure_benign_window=`1,551` (FPR `9.988%`, `61.87%` of FPs) vs mixed_window=`956` (FPR `13.416%`)
- **AT state:** first update window=`None`, updates=`6`, rollbacks=`0`, eff_thr=`None..None`

| Phase × Window Type | Exit-3/All FPs |
|---|---:|
| `during_attack_burst|mixed_window` | 844 |
| `post_at_quiet|mixed_window` | 112 |
| `post_at_quiet|pure_benign_window` | 1,196 |
| `warmup_pre_at|pure_benign_window` | 355 |

| Channel Flags (`src|sr|pe|osr`) | Exit-3 FPs |
|---|---:|
| `src=1|sr=0|pe=0|osr=0` | 2,092 |
| `src=-1|sr=0|pe=0|osr=0` | 401 |
| `src=0|sr=0|pe=0|osr=0` | 13 |

## `v853_q8_0` (FP=2,507 / 22,655, FPR=11.066%)

- **Exit-3 share of all FPs:** `2,506 / 2,507` (`99.96%`)
- **Temporal split:** quiet_gap=`1,663` (FPR `8.598%`, `66.33%` of FPs) vs during_attack_burst=`844` (FPR `25.475%`)
- **Window-contamination split:** pure_benign_window=`1,551` (FPR `9.988%`, `61.87%` of FPs) vs mixed_window=`956` (FPR `13.416%`)
- **AT state:** first update window=`None`, updates=`6`, rollbacks=`0`, eff_thr=`None..None`

| Phase × Window Type | Exit-3/All FPs |
|---|---:|
| `during_attack_burst|mixed_window` | 844 |
| `post_at_quiet|mixed_window` | 112 |
| `post_at_quiet|pure_benign_window` | 1,196 |
| `warmup_pre_at|pure_benign_window` | 355 |

| Channel Flags (`src|sr|pe|osr`) | Exit-3 FPs |
|---|---:|
| `src=1|sr=0|pe=0|osr=0` | 2,092 |
| `src=-1|sr=0|pe=0|osr=0` | 401 |
| `src=0|sr=0|pe=0|osr=0` | 13 |
