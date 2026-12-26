#!/usr/bin/env bash
# =============================================================================
# Raspberry Pi 4 Runner — Phase 1 (py-spy CPU profile) & Phase 2 (live capture)
# Host: admin@Ras4 (venv_int8, ort_threads=1)
#
# Usage:
#   bash ~/datn_ids/V8_1_RPi4/run_rpi4_phase1_2.sh --phase 1
#   bash ~/datn_ids/V8_1_RPi4/run_rpi4_phase1_2.sh --phase 2 --duration 180
#   bash ~/datn_ids/V8_1_RPi4/run_rpi4_phase1_2.sh --phase all --duration 180
# =============================================================================
set -euo pipefail

PHASE="all"
DUR="180"
PREC_LIVE="fp32"
IFACE="wlan0"
FILTER="tcp port 1883 or udp"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --duration) DUR="$2"; shift 2 ;;
    --precision-live) PREC_LIVE="$2"; shift 2 ;;
    --iface) IFACE="$2"; shift 2 ;;
    --filter) FILTER="$2"; shift 2 ;;
    *) echo "[ERR] Unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY="${PY:-$HOME/datn_ids/venv_int8/bin/python3}"
APP="${APP:-$HOME/datn_ids/V8_1_RPi4}"
LOCK_T3="${LOCK_T3:-/home/admin/sdcard/t3_blind/locked_v3_flowconsistent}"
OUT_BASE="${OUT_BASE:-/home/admin/sdcard/rpi4_phase1_2}"

mkdir -p "$OUT_BASE"
echo "[PHASE1-2] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[PHASE1-2] Host: $(uname -a)"
if command -v vcgencmd >/dev/null 2>&1; then
  echo "[PHASE1-2] Temp: $(vcgencmd measure_temp) | Throttled: $(vcgencmd get_throttled)"
fi

if [[ "$PHASE" == "1" || "$PHASE" == "all" ]]; then
  echo "=== [PHASE 1] py-spy Sampling CPU Breakdown on t3_blind (int8_ptq_mixed, ort_threads=1) ==="
  if ! command -v py-spy >/dev/null 2>&1 && [[ ! -x "$(dirname "$PY")/py-spy" ]]; then
    echo "[PHASE 1] Installing py-spy into venv_int8..."
    "$PY" -m pip install --upgrade py-spy
  fi
  "$PY" "$APP/rpi4_pyspy_profile.py" \
    --lock-dir "$LOCK_T3" \
    --precision int8_ptq_mixed \
    --ort-threads 1 \
    --rate 100 \
    --out "$OUT_BASE/pyspy_t3_blind"
fi

if [[ "$PHASE" == "2" || "$PHASE" == "all" ]]; then
  echo "=== [PHASE 2] Live Capture IDS + Drop Telemetry (iface=$IFACE, duration=${DUR}s, precision=$PREC_LIVE) ==="
  echo "[PHASE 2] Broker check (port 1883):"
  ss -tlnp 2>/dev/null | grep 1883 || true
  pgrep -a mosquitto || echo "[WARN] mosquitto process not detected!"
  sudo "$PY" "$APP/rpi4_live_capture_eval.py" \
    --iface "$IFACE" \
    --filter "$FILTER" \
    --precision "$PREC_LIVE" \
    --ort-threads 1 \
    --max-packets 512 \
    --max-buffer-seconds 10.0 \
    --adaptive-flush-seconds 2.0 \
    --duration "$DUR" \
    --out "$OUT_BASE/live_capture_${IFACE}"
fi

echo "[PHASE1-2] Finished UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[PHASE1-2] Outputs saved under: $OUT_BASE"
