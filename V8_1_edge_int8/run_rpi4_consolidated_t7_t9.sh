#!/usr/bin/env bash
# =============================================================================
# Consolidated Single-Shot Raspberry Pi 4 Measurement Batch (T7 + T9 sweet spot)
# Host: admin@Ras4 (venv_int8, ort_threads=1)
# Purpose: Run ALL remaining Pi 4 measurements in ONE unattended batch after
#          pushing T7-optimized runtime files.
# Expected wall time: ~45-55 minutes total.
# =============================================================================
set -euo pipefail

PY="${HOME}/datn_ids/venv_int8/bin/python3"
EDGE="${HOME}/datn_ids/V8_1_RPi4"
T2="${HOME}/datn_ids/T2_mqtt_testbed"
LOCK_T3="/home/admin/sdcard/t3_blind/locked_v3_flowconsistent"
PCAP_T3_ATK="/home/admin/sdcard/t3_blind/pcaps/attack_session.pcap"
OUT="/home/admin/sdcard/t7_rpi4"

mkdir -p "${OUT}"
echo "[BATCH] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[BATCH] Host: $(uname -a)"
echo "[BATCH] Temp: $(vcgencmd measure_temp 2>/dev/null || echo N/A) | Throttled: $(vcgencmd get_throttled 2>/dev/null || echo N/A)"

# 1. Verify T7 unit tests & pause/resume parity on Pi 4
echo "=== [1/5] T7 & Resume Parity Verification ==="
"${PY}" "${EDGE}/verify_t7_optimization.py"
if [ -f "${EDGE}/verify_resume_edge.py" ]; then
  "${PY}" "${EDGE}/verify_resume_edge.py" int8_ptq_mixed
else
  echo "[SKIP] verify_resume_edge.py not present on Pi 4 bundle"
fi

# 2. T7 Post-Optimization cProfile Breakdown (~1 min)
echo "=== [2/5] T7 Post-Optimization cProfile Breakdown ==="
"${PY}" "${EDGE}/t5_profile_breakdown.py" \
  --pcap "${PCAP_T3_ATK}" \
  --limit-per-file 50000 \
  --out "${OUT}/profile_breakdown"

# 3. T7 Post-Optimization Throughput Stress (paced multiprocess, ~2.5 min)
echo "=== [3/5] T7 Post-Optimization Throughput Stress ==="
"${PY}" "${EDGE}/t5_throughput_stress.py" \
  --pcap "${PCAP_T3_ATK}" \
  --mode paced \
  --rates 200 500 800 1000 1200 1500 2000 \
  --duration 12 \
  --out "${OUT}/throughput_stress_mp"

# 4. T7 Full t3_blind (1,069,467 pkts) Throughput & SHA-256 Check (3x repeats, ~30 min)
echo "=== [4/5] T7 Full t3_blind Benchmark (3 repeats, int8_ptq_mixed) ==="
"${PY}" "${EDGE}/t5_rpi4_ablation.py" \
  --lock-dir "${LOCK_T3}" \
  --repeats 3 \
  --configs t3_conformal_q8_0 \
  --out "${OUT}/ablation_t7_3x"

# 5. T9 Pi 4 Sweet-Spot Check: 512 / 10s on t3_blind (~11 min)
echo "=== [5/5] T9 Sweet-Spot Check (512 / 10s on t3_blind) ==="
mkdir -p "${OUT}/t9_512_10s"
"${PY}" - "${LOCK_T3}" "${OUT}/t9_512_10s" <<'PYEOF'
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "datn_ids" / "V8_1_RPi4"))
from t5_rpi4_ablation import load_attack_events, verify_locked_dataset
from t5_detection_latency import analyze_latency_run

lock_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
run_out = out_dir / "run_512_10s"
lock_doc = verify_locked_dataset(lock_dir)
pcaps = [e["file"] for e in lock_doc["inputs_pcaps"]]
subprocess.check_call([
    sys.executable, str(Path.home() / "datn_ids" / "V8_1_RPi4" / "run_v8_edge.py"),
    "--precision", "int8_ptq_mixed", "--ort-threads", "1",
    "--adaptive-behavior", "--continuous-stream", "--conformal-eefp",
    "--max-packets", "512", "--max-buffer-seconds", "10.0",
    "--pcap", *pcaps, "--out", str(run_out),
], stdout=subprocess.DEVNULL)
events = load_attack_events(Path(lock_doc["_resolved_attack_log"]) if lock_doc.get("_resolved_attack_log") else None)
pkt_labels = (lock_dir / "packet_labels.u8").read_bytes()
tid_path = lock_dir / "packet_type_ids.u8"
pkt_tids = tid_path.read_bytes() if (lock_doc.get("artifacts", {}).get("packet_type_ids.u8") and tid_path.is_file()) else None
res = analyze_latency_run(run_out, lock_doc, pkt_labels, pkt_tids, events)
(out_dir / "T9_RPI4_512_10S.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
ov = res["overall_tp_latency"]
print(f"[T9 512/10s] F1={res['f1']*100:.3f}% FPR={res['fpr']*100:.3f}% p50={ov['p50_ms']:.1f}ms p95={ov['p95_ms']:.1f}ms p99={ov['p99_ms']:.1f}ms pps={res['throughput_pkt_s']:.1f}")
PYEOF

echo "[BATCH] Finished UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[BATCH] Outputs saved in ${OUT}"
