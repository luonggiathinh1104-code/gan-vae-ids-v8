# Clean Sequential Benchmarks: Neural-Only Early Exit & Serfling vs Fixed-128

- **Created (UTC):** `2026-12-26T10:14:32Z`
- **Hardware Host:** `ThinhLuong (AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD)` | **ORT Threads:** `1` | **Mode:** strictly sequential (1 process at a time)

## Part A — Full `t4_blind_8h` (`1,237,447` pkts) Neural-Only EE vs No-EE (`n=1` full sequential pair)

| Variant | Mode | Neural-Only (s) | Pipeline (s) | Throughput (pkt/s) | Neural Share | Decoder Rows |
|---|---|---:|---:|---:|---:|---:|
| `v853_fp32` | `with_ee` | 2.252 | 342.72 | 3,610.7 | 0.66% | 148,930 |
| `v853_fp32` | `no_ee` | 1.918 | 511.73 | 2,418.2 | 0.37% | 180,561 |
> **`v853_fp32` full `t4_blind_8h` savings:** neural-only **`-17.37%`** (`-0.333s`), decoder rows **`17.52%`** (`31,631`), full pipeline **`33.03%`**.
| `v853_q8_0` | `with_ee` | 2.536 | 358.40 | 3,452.7 | 0.71% | 143,273 |
| `v853_q8_0` | `no_ee` | 1.591 | 460.94 | 2,684.6 | 0.35% | 172,266 |
> **`v853_q8_0` full `t4_blind_8h` savings:** neural-only **`-59.36%`** (`-0.945s`), decoder rows **`16.83%`** (`28,993`), full pipeline **`22.25%`**.

## Part A (Repeated) — `200,000`-pkt Mixed Subset (`n=3` ABABAB sequential)

| Variant | Mode | Neural-Only Mean ± SD (s) | Pipeline Mean ± SD (s) | Neural Saved | Decoder Saved | Pipeline Saved |
|---|---|---:|---:|---:|---:|---:|
| `v853_fp32` | `with_ee` | 0.402 ± 0.074 | 68.54 ± 19.00 | -18.95% | 18.19% | 30.07% |
| `v853_fp32` | `no_ee` | 0.296 ± 0.027 | 78.91 ± 10.64 | -18.95% | 18.19% | 30.07% |
| `v853_q8_0` | `with_ee` | 0.371 ± 0.009 | 57.37 ± 0.57 | -57.69% | 17.57% | 7.98% |
| `v853_q8_0` | `no_ee` | 0.253 ± 0.039 | 69.93 ± 13.66 | -57.69% | 17.57% | 7.98% |

## Part B — Full `t4_blind_8h` Strictly Sequential Serfling vs Fixed-128 (`n=1` pair + `n=3` subset)

| Variant | Scope | Serfling (s) | Fixed-128 (s) | Δs | Δ% | FP (Serf / Fix) | F1 (Serf / Fix) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v852_t3_q8_0` | full 1.24M | 378.78 | 295.39 | +83.39s | +28.23% | 22,940 / 23,090 | 98.367% / 98.357% |
| `v852_t3_q8_0` | 200k ×3 ABABAB | 50.73 ± 0.26 | 51.61 ± 1.09 | -1.03s | -2.00% | — | — |
| `v853_fp32` | full 1.24M | 423.06 | 356.07 | +66.99s | +18.81% | 8,506 / 8,506 | 99.364% / 99.364% |
| `v853_fp32` | 200k ×3 ABABAB | 70.87 ± 9.59 | 71.74 ± 7.68 | +2.56s | +3.74% | — | — |
