#!/usr/bin/env bash
# =============================================================================
# Turnkey Raspberry Pi 4 Group C Runner (Mục 1 + Mục 2 + Mục 3)
# Host: admin@Ras4 (192.168.1.189, venv_int8, ort_threads=1)
#
# Usage on Pi 4:
#   bash ~/datn_ids/V8_1_RPi4/run_rpi4_group_c.sh --step 1       # V8.5.3 FP32+Q8_0 on t4_blind_8h & t3_blind
#   bash ~/datn_ids/V8_1_RPi4/run_rpi4_group_c.sh --step 2       # 31-min live wlan0 capture (V8.5.3 FP32 + wall latency)
#   bash ~/datn_ids/V8_1_RPi4/run_rpi4_group_c.sh --step 3       # T4 models_v2 baselines on t3_blind
#   bash ~/datn_ids/V8_1_RPi4/run_rpi4_group_c.sh --step 12      # Step 1 then Step 2
# =============================================================================
set -euo pipefail

STEP="1"
LIVE_DURATION="1860"
IFACE="wlan0"
FILTER="tcp port 1883 or udp"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --step) STEP="$2"; shift 2 ;;
    --live-duration) LIVE_DURATION="$2"; shift 2 ;;
    --iface) IFACE="$2"; shift 2 ;;
    --filter) FILTER="$2"; shift 2 ;;
    *) echo "[ERR] Unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY="${PY:-$HOME/datn_ids/venv_int8/bin/python3}"
APP="${APP:-$HOME/datn_ids/V8_1_RPi4}"
OUT_BASE="${OUT_BASE:-/home/admin/sdcard/rpi4_group_c}"
T4_LOCK="${T4_LOCK:-/home/admin/sdcard/t4_blind_8h/locked}"
T3_LOCK="${T3_LOCK:-/home/admin/sdcard/t3_blind/locked_v3_flowconsistent}"

mkdir -p "$OUT_BASE"
echo "[GROUP-C] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) | step=$STEP"
echo "[GROUP-C] Host: $(uname -a)"
if command -v vcgencmd >/dev/null 2>&1; then
  echo "[GROUP-C] Temp: $(vcgencmd measure_temp) | Throttled: $(vcgencmd get_throttled)"
fi

if [[ "$STEP" == "1" || "$STEP" == "12" || "$STEP" == "all" ]]; then
  echo "=== [MỤC 1] Canonical V8.5.3 FP32 & Q8_0 on t4_blind_8h + t3_blind ==="
  "$PY" "$APP/eval_rpi4_v853_benchmark.py" \
    --t4-lock-dir "$T4_LOCK" \
    --t3-lock-dir "$T3_LOCK" \
    --precisions fp32 int8_ptq_mixed \
    --ort-threads 1 \
    --out "$OUT_BASE/v853_bench"
fi

if [[ "$STEP" == "2" || "$STEP" == "12" || "$STEP" == "all" ]]; then
  echo "=== [MỤC 2] Live Capture wlan0 (${LIVE_DURATION}s, V8.5.3 FP32, wall-clock latency + drop telemetry) ==="
  pgrep -a mosquitto || echo "[WARN] mosquitto process not detected!"
  sudo "$PY" "$APP/rpi4_live_capture_eval.py" \
    --iface "$IFACE" \
    --filter "$FILTER" \
    --precision fp32 \
    --ort-threads 1 \
    --max-packets 512 \
    --max-buffer-seconds 10.0 \
    --adaptive-flush-seconds 2.0 \
    --duration "$LIVE_DURATION" \
    --out "$OUT_BASE/live_30min_v853_fp32"
fi

if [[ "$STEP" == "3" || "$STEP" == "all" ]]; then
  echo "=== [MỤC 3] T4 baselines (models_v2, repeats=5) on t3_blind ==="
  "$PY" "$APP/t4_eval_baselines.py" \
    --mode locked \
    --lock-dir "$T3_LOCK" \
    --models-dir "$APP/t4_baselines/models_v2" \
    --repeats 5 \
    --ort-threads 1 \
    --out "$OUT_BASE/t4_t3_blind_rpi4_v2"
fi

echo "[GROUP-C] Finished UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[GROUP-C] Pull back from Windows PowerShell:"
echo "  scp -r admin@192.168.1.189:$OUT_BASE \"d:\\DATN(1)\\DATN\\ĐATN\\V8_1_edge_int8\\outputs\\\""
