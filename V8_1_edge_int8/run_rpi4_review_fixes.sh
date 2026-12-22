#!/usr/bin/env bash
# Ready-to-run Raspberry Pi 4 consolidated script for remaining hardware-only review items:
#   1. T4 updated baselines (fixed Isolation Forest + rolling adaptive group) on t4_blind_8h
#   2. T5.1 5x interleaved ablation (incl. no_at, no_eefp, v85, fp32, q8_0) on t4_blind_8h
#   3. py-spy sampling CPU profile on the EXACT same t4_blind_8h attack_session.pcap (if installed)
#
# Usage on admin@Ras4:
#   chmod +x ~/datn_ids/V8_1_RPi4/run_rpi4_review_fixes.sh
#   nohup bash ~/datn_ids/V8_1_RPi4/run_rpi4_review_fixes.sh > /home/admin/sdcard/review_fixes_rpi4.log 2>&1 &
set -euo pipefail

PY="${PY:-$HOME/datn_ids/venv_int8/bin/python3}"
APP="${APP:-$HOME/datn_ids/V8_1_RPi4}"
LOCK_DIR="${LOCK_DIR:-/home/admin/sdcard/t4_blind_8h/locked}"
OUT_BASE="${OUT_BASE:-/home/admin/sdcard/review_fixes_rpi4}"
MODELS_DIR="${MODELS_DIR:-$APP/t4_baselines/models_v2}"
V8_REF="${V8_REF:-/home/admin/sdcard/t4_blind_8h/eval_v852_t3_blind/T2_EVALUATION_REPORT.json}"

mkdir -p "$OUT_BASE"
echo "[REVIEW-FIXES RPI4] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[REVIEW-FIXES RPI4] Host: $(uname -a)"
if command -v vcgencmd >/dev/null 2>&1; then
  echo "[REVIEW-FIXES RPI4] Temp: $(vcgencmd measure_temp) | Throttled: $(vcgencmd get_throttled)"
fi

echo "=== [1/3] T4 baselines (fixed IF + adaptive group) on t4_blind_8h (repeats=5) ==="
"$PY" "$APP/t4_eval_baselines.py" \
  --mode locked \
  --lock-dir "$LOCK_DIR" \
  --models-dir "$MODELS_DIR" \
  --repeats 5 \
  --ort-threads 1 \
  --v8-ref-json "$V8_REF" \
  --out "$OUT_BASE/t4_blind8h_rpi4_v2"

echo "=== [2/3] T5.1 interleaved ablation (5x) on t4_blind_8h ==="
"$PY" "$APP/t5_rpi4_ablation.py" \
  --lock-dir "$LOCK_DIR" \
  --repeats 5 \
  --ort-threads 1 \
  --out "$OUT_BASE/ablation_t4_blind8h_5x"

echo "=== [3/3] py-spy sampling CPU breakdown on t4_blind_8h attack_session.pcap ==="
if command -v py-spy >/dev/null 2>&1; then
  py-spy record --rate 100 --format speedscope \
    -o "$OUT_BASE/pyspy_t4_blind8h.speedscope.json" -- \
    "$PY" "$APP/runtime/run.py" \
      --pcap "$LOCK_DIR/../pcaps/attack_session.pcap" \
      --precision int8_ptq_mixed \
      --ort-threads 1 \
      --adaptive-behavior \
      --continuous-stream \
      --conformal-eefp \
      --limit-per-file 50000 \
      --out "$OUT_BASE/pyspy_run_tmp"
  rm -rf "$OUT_BASE/pyspy_run_tmp"
  echo "[PY-SPY DONE] Saved -> $OUT_BASE/pyspy_t4_blind8h.speedscope.json"
else
  echo "[PY-SPY SKIPPED] Install with: $PY -m pip install py-spy"
fi

echo "[REVIEW-FIXES RPI4] Finished UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
