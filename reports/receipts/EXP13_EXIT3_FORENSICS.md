# Exp 1.3 Exit-3 False Positive Forensic Analysis

- **Created (UTC):** `2026-12-26T10:57:05Z`
- **Dataset:** `Exp 1.3` same-interface `wlan0` (`194,883` packets, `22,655` benign)

## `v853_fp32` (FP=2,507 / 22,655, FPR=11.066%)

- **Exit-3 share of all FPs:** `2,506 / 2,507` (`99.96%`)
- **Temporal split (`tol = 0.0s`, exact `attack_log.csv`):** quiet_gap=`1,663/19,342` (`8.598%`) vs during_attack_burst=`844/3,313` (`25.475%`)
- **Temporal split (`tol = ±1.5s`):** quiet_gap=`1,637/18,731` (`8.740%`) vs during_attack_burst=`870/3,924` (`22.171%`)
- **Window-contamination split:** pure_benign_window=`1,551/15,529` (`9.988%`) vs mixed_window=`956/7,126` (`13.416%`)
- **Pure-benign windows by `adaptation_state` (`windows.jsonl`):** `source_nominal`=113/113 (`100.000%`), `warming_up`=501/630 (`79.524%`), `adapted`=937/14,786 (`6.337%`)
- **AT state:** refreshed_windows=`[4, 5, 7, 237, 407, 408]`, warmup_windows_list=`[2, 3]`, updates=`6`, rollbacks=`0`
- **All FPs by `scorer_reference_generation`:** `{'gen_0': 1407, 'gen_1': 402, 'gen_2': 178, 'gen_3': 520}` (note: generic `reference_generation` column stays `0` on Exit-3 FPs)

| `adaptation_state` × Window Type | FPs |
|---|---:|
| `adapted|mixed_window` | 956 |
| `adapted|pure_benign_window` | 937 |
| `source_nominal|pure_benign_window` | 113 |
| `warming_up|pure_benign_window` | 501 |

| Channel Flags (`src|sr|pe|osr`) | Exit-3 FPs |
|---|---:|
| `src=1|sr=0|pe=0|osr=0` | 2,092 |
| `src=-1|sr=0|pe=0|osr=0` | 401 |
| `src=0|sr=0|pe=0|osr=0` | 13 |

## `v853_q8_0` (FP=2,507 / 22,655, FPR=11.066%)

- **Exit-3 share of all FPs:** `2,506 / 2,507` (`99.96%`)
- **Temporal split (`tol = 0.0s`, exact `attack_log.csv`):** quiet_gap=`1,663/19,342` (`8.598%`) vs during_attack_burst=`844/3,313` (`25.475%`)
- **Temporal split (`tol = ±1.5s`):** quiet_gap=`1,637/18,731` (`8.740%`) vs during_attack_burst=`870/3,924` (`22.171%`)
- **Window-contamination split:** pure_benign_window=`1,551/15,529` (`9.988%`) vs mixed_window=`956/7,126` (`13.416%`)
- **Pure-benign windows by `adaptation_state` (`windows.jsonl`):** `source_nominal`=113/113 (`100.000%`), `warming_up`=501/630 (`79.524%`), `adapted`=937/14,786 (`6.337%`)
- **AT state:** refreshed_windows=`[4, 5, 7, 237, 407, 408]`, warmup_windows_list=`[2, 3]`, updates=`6`, rollbacks=`0`
- **All FPs by `scorer_reference_generation`:** `{'gen_0': 1407, 'gen_1': 402, 'gen_2': 178, 'gen_3': 520}` (note: generic `reference_generation` column stays `0` on Exit-3 FPs)

| `adaptation_state` × Window Type | FPs |
|---|---:|
| `adapted|mixed_window` | 956 |
| `adapted|pure_benign_window` | 937 |
| `source_nominal|pure_benign_window` | 113 |
| `warming_up|pure_benign_window` | 501 |

| Channel Flags (`src|sr|pe|osr`) | Exit-3 FPs |
|---|---:|
| `src=1|sr=0|pe=0|osr=0` | 2,092 |
| `src=-1|sr=0|pe=0|osr=0` | 401 |
| `src=0|sr=0|pe=0|osr=0` | 13 |
