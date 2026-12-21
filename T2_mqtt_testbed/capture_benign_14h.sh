#!/usr/bin/env bash
# T2 Raspberry Pi 4 Benign Capture Script (default: 14 hours, hourly PCAP rotation)
# Usage:
#   sudo bash capture_benign_14h.sh [DURATION_HOURS] [IFACE] [OUT_DIR]
# Example (14 hours on eth0):
#   sudo bash capture_benign_14h.sh 14 eth0 ~/t2_capture/benign

set -euo pipefail

DURATION_HOURS="${1:-14}"
IFACE="${2:-any}"
OUT_DIR="${3:-./t2_benign_pcaps}"
FILTER="${4:-tcp port 1883 or udp or icmp or arp}"

DURATION_SEC="$(python3 -c "print(int(float('${DURATION_HOURS}') * 3600))")"
mkdir -p "${OUT_DIR}"

START_EPOCH="$(date +%s.%N)"
START_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "[T2-CAPTURE] Starting ${DURATION_HOURS}h (${DURATION_SEC}s) capture on iface=${IFACE}"
echo "[T2-CAPTURE] Filter: ${FILTER}"
echo "[T2-CAPTURE] Output: ${OUT_DIR}/benign_%Y%m%d_%H%M%S.pcap (rotated every 3600s)"

tcpdump -i "${IFACE}" -Z root -s 0 -n -U -G 3600 -w "${OUT_DIR}/benign_%Y%m%d_%H%M%S.pcap" "${FILTER}" &
TCPDUMP_PID=$!

cleanup() {
  if kill -0 "${TCPDUMP_PID}" 2>/dev/null; then
    echo "[T2-CAPTURE] Stopping tcpdump cleanly (SIGTERM)..."
    kill -TERM "${TCPDUMP_PID}" || true
    wait "${TCPDUMP_PID}" || true
  fi
}
trap cleanup INT TERM

sleep "${DURATION_SEC}" || true
cleanup

END_EPOCH="$(date +%s.%N)"
END_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

python3 - <<PY
import json, pathlib, hashlib
out_dir = pathlib.Path("${OUT_DIR}")
pcaps = sorted(out_dir.glob("benign_*.pcap"))
files = []
for p in pcaps:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4*1024*1024), b""):
            h.update(b)
    files.append({"file": p.name, "bytes": p.stat().st_size, "sha256": h.hexdigest()})
meta = {
    "role": "benign_baseline_capture",
    "duration_hours_requested": float("${DURATION_HOURS}"),
    "interface": "${IFACE}",
    "bpf_filter": "${FILTER}",
    "start_utc": "${START_ISO}",
    "end_utc": "${END_ISO}",
    "start_epoch": float("${START_EPOCH}"),
    "end_epoch": float("${END_EPOCH}"),
    "files": files,
}
(out_dir / "capture_benign_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"[T2-CAPTURE] Saved {len(files)} PCAP files + capture_benign_meta.json")
PY
