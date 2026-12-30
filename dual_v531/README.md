# Dual V5.3.1 Deployment Clean (Raspberry Pi 4 / Linux & Windows)

- **Scope:** Edge-only, Rule-free, Unsupervised Online Domain Adaptation (frozen GAN-VAE, frozen Dual V5.0.1 Clean AT, zero refresh schedules, zero protocol rules, zero supervised EEFP).
- **Quantization:** `Q8_0 (W8A32, block_size=16)` — 8-bit weight compression (`151,415 B -> 52,518 B`, `2.88x`) with FP32 runtime dequantization.
- **Modes (deployment-only):**
  - `kish-dual-joint`: EE OFF (100% Encoder Tail + 100% Decoder).
  - `kish-dual-ee-s2` (default): Stage-2 mathematical lower-bound Decoder skip (`51.23%` Decoder skipped across 8 datasets; `2,863,501/2,863,502` agreement with `Q8_0 Joint`).
- **Verify after unzip:** `python3 -B -X utf8 verify_package.py`
- **Benchmark:** `python3 -B -X utf8 bench_rpi4.py --pcap <file.pcap> --rounds 3 --out bench_out`
