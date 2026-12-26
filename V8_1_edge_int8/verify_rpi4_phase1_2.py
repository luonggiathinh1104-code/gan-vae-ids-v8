# -*- coding: utf-8 -*-
"""Local verification & patch packager for RPi4 Phase 1 (py-spy) & Phase 2 (live capture).

Checks:
  1. parse_speedscope() handles both `sampled` and `evented` speedscope JSONs (incl. native libonnxruntime frames)
     and bucket shares sum to 100.0%.
  2. parse_tcpdump_stderr() parses 0-drop, kernel-drop, and interface-drop summaries accurately.
  3. Pipes the first 1,500 packets of a real local PCAP into rpi4_live_capture_eval.py --stdin-pcap
     and verifies exit 0, queue_dropped_packets == 0, packets_ingested == packets_emitted == 1500,
     and valid LIVE_CAPTURE_REPORT.json / .md outputs.
  4. Asserts run_rpi4_phase1_2.sh uses pure LF (zero CR bytes).
  5. Optional --build-patch writes outputs/rpi4_phase1_2_patch.tar.gz with the 4 new scripts + 6 updated runtime/ files.
"""
import argparse
import json
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
T2_ROOT = EDGE_ROOT.parent / 'T2_mqtt_testbed'
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from rpi4_pyspy_profile import parse_speedscope
from rpi4_live_capture_eval import parse_tcpdump_stderr

PATCH_FILES = [
    'rpi4_pyspy_profile.py',
    'rpi4_live_capture_eval.py',
    'verify_rpi4_phase1_2.py',
    'run_rpi4_phase1_2.sh',
    'runtime/run.py',
    'runtime/drift/target_reference.py',
    'runtime/early_exit/conformal_eefp.py',
    'runtime/early_exit/early_diverse.py',
    'runtime/io/packet_io.py',
    'runtime/io/session_stream.py',
]


def _extract_prefix_pcap(src: Path, max_packets: int) -> bytes:
    raw = src.read_bytes()
    hdr = raw[:24]
    magic = hdr[:4]
    if magic in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1'):
        endian = '<'
    elif magic in (b'\xa1\xb2\xc3\xd4', b'\xa1\xb2\x3c\x4d'):
        endian = '>'
    else:
        raise ValueError(f'Unsupported magic in {src}: {magic!r}')
    out = bytearray(hdr)
    off = 24
    count = 0
    while off + 16 <= len(raw) and count < max_packets:
        _sec, _frac, cap, _wire = struct.unpack_from(endian + 'IIII', raw, off)
        end = off + 16 + cap
        if end > len(raw):
            break
        out.extend(raw[off:end])
        off = end
        count += 1
    assert count == max_packets, f'Expected {max_packets} packets, got {count}'
    return bytes(out)


def test_speedscope_parsers(tmp: Path):
    sampled_doc = {
        'shared': {
            'frames': [
                {'name': 'main', 'file': '/home/admin/datn_ids/V8_1_RPi4/runtime/run.py', 'line': 300},
                {'name': 'extract_features', 'file': '/home/admin/datn_ids/V8_1_RPi4/runtime/core/features.py', 'line': 80},
                {'name': 'OrtRun', 'file': '/usr/lib/libonnxruntime.so.1.18', 'line': 0},
                {'name': 'parse_pkt', 'file': '/home/admin/datn_ids/V8_1_RPi4/runtime/io/packet_io.py', 'line': 42},
                {'name': 'update_ref', 'file': '/home/admin/datn_ids/V8_1_RPi4/runtime/drift/target_reference.py', 'line': 95},
            ]
        },
        'profiles': [
            {
                'type': 'sampled',
                'samples': [[0, 1], [0, 2], [0, 3], [0, 4]],
                'weights': [40, 25, 25, 10],
            }
        ],
    }
    sp = tmp / 'sampled.json'
    sp.write_text(json.dumps(sampled_doc), encoding='utf-8')
    res = parse_speedscope(sp)
    assert res['total_samples'] == 4
    assert abs(sum(res['buckets_pct'].values()) - 100.0) < 0.01
    assert abs(res['buckets_pct']['Window Feature Extraction'] - 40.0) < 0.01
    assert abs(res['buckets_pct']['ONNX Neural & Early-Exit'] - 25.0) < 0.01
    assert abs(res['buckets_pct']['PCAP Read & Parsing'] - 25.0) < 0.01
    assert abs(res['buckets_pct']['Online Drift Adaptation (AT)'] - 10.0) < 0.01

    evented_doc = {
        'shared': {
            'frames': [
                {'name': 'inspect_mqtt', 'file': '/x/runtime/protocol/mqtt.py', 'line': 12},
                {'name': 'MlasGemm', 'file': 'libonnxruntime.so', 'line': 0},
            ]
        },
        'profiles': [
            {
                'type': 'evented',
                'events': [
                    {'type': 'O', 'frame': 0, 'at': 0.0},
                    {'type': 'O', 'frame': 1, 'at': 6.0},
                    {'type': 'C', 'frame': 1, 'at': 10.0},
                    {'type': 'C', 'frame': 0, 'at': 10.0},
                ],
            }
        ],
    }
    ep = tmp / 'evented.json'
    ep.write_text(json.dumps(evented_doc), encoding='utf-8')
    res2 = parse_speedscope(ep)
    assert abs(sum(res2['buckets_pct'].values()) - 100.0) < 0.01
    assert abs(res2['buckets_pct']['Protocol & Session Inspection'] - 60.0) < 0.01
    assert abs(res2['buckets_pct']['ONNX Neural & Early-Exit'] - 40.0) < 0.01
    print('[PASS] parse_speedscope() sampled + evented + native libonnxruntime')


def test_tcpdump_parser():
    s0 = 'tcpdump: listening on wlan0\n9230 packets captured\n9230 packets received by filter\n0 packets dropped by kernel\n'
    p0 = parse_tcpdump_stderr(s0)
    assert p0['packets_captured'] == 9230
    assert p0['packets_received_by_filter'] == 9230
    assert p0['packets_dropped_by_kernel'] == 0
    assert p0['packets_dropped_by_interface'] is None

    s1 = '15000 packets captured\n15240 packets received by filter\n240 packets dropped by kernel\n12 packets dropped by interface\n'
    p1 = parse_tcpdump_stderr(s1)
    assert p1['packets_dropped_by_kernel'] == 240
    assert p1['packets_dropped_by_interface'] == 12
    print('[PASS] parse_tcpdump_stderr() 0-drop, kernel-drop, interface-drop')


def test_lf_line_endings():
    sh_path = EDGE_ROOT / 'run_rpi4_phase1_2.sh'
    raw = sh_path.read_bytes()
    assert b'\r' not in raw, 'CR byte found in run_rpi4_phase1_2.sh — must be pure LF!'
    print('[PASS] run_rpi4_phase1_2.sh pure LF (0 CR bytes)')


def test_live_stdin_pcap(tmp: Path, n_pkts: int = 1500):
    candidates = [
        T2_ROOT / 'exp_1_1b_1_2b_pcaps' / 'lan_benign_blind_v2.pcap',
        T2_ROOT / 'exp_1_1_1_2_pcaps' / 'lan_benign_control.pcap',
        EDGE_ROOT.parent / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap',
    ]
    src = next((c for c in candidates if c.is_file()), None)
    assert src is not None, f'No local testbed PCAP found in {candidates}'

    payload = _extract_prefix_pcap(src, n_pkts)
    out_dir = tmp / 'live_stdin_out'
    cmd = [
        sys.executable, str(EDGE_ROOT / 'rpi4_live_capture_eval.py'),
        '--stdin-pcap',
        '--precision', 'fp32',
        '--ort-threads', '1',
        '--max-packets', '512',
        '--max-buffer-seconds', '10.0',
        '--adaptive-flush-seconds', '2.0',
        '--duration', '0',
        '--quiet-normal',
        '--out', str(out_dir),
    ]
    res = subprocess.run(cmd, input=payload, capture_output=True, timeout=60)
    if res.returncode != 0:
        print(res.stdout.decode('utf-8', errors='replace'))
        print(res.stderr.decode('utf-8', errors='replace'), file=sys.stderr)
        raise AssertionError(f'rpi4_live_capture_eval.py failed with code {res.returncode}')

    rep_json = out_dir / 'LIVE_CAPTURE_REPORT.json'
    rep_md = out_dir / 'LIVE_CAPTURE_REPORT.md'
    assert rep_json.is_file() and rep_md.is_file(), 'Missing LIVE_CAPTURE_REPORT artifacts'
    rep = json.loads(rep_json.read_text(encoding='utf-8'))
    assert rep['queue_dropped_packets'] == 0, f'Unexpected queue drop: {rep["queue_dropped_packets"]}'
    assert rep['packets_ingested'] == n_pkts, f'Ingested {rep["packets_ingested"]} != {n_pkts}'
    assert rep['packets_emitted'] == n_pkts, f'Emitted {rep["packets_emitted"]} != {n_pkts}'
    assert rep['windows_flushed'] >= 3, f'Expected >=3 windows for {n_pkts} pkts, got {rep["windows_flushed"]}'
    print(f'[PASS] rpi4_live_capture_eval.py --stdin-pcap ({n_pkts} pkts from {src.name}, 0 drops, {rep["windows_flushed"]} windows, {rep["peak_rss_mb"]:.1f} MB RSS)')


def build_patch_tarball(out_tar: Path):
    missing = [rel for rel in PATCH_FILES if not (EDGE_ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing patch files: {missing}')
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(out_tar), 'w:gz') as tf:
        for rel in PATCH_FILES:
            p = EDGE_ROOT / rel
            ti = tf.gettarinfo(str(p), arcname=rel)
            ti.mode = 0o755 if rel.endswith('.sh') else 0o644
            with p.open('rb') as f:
                tf.addfile(ti, f)
    # Re-open & verify exact listing
    with tarfile.open(str(out_tar), 'r:gz') as tf:
        names = tf.getnames()
    assert names == PATCH_FILES, f'Tarball mismatch: {names}'
    print(f'[PATCH BUILT] {out_tar} | size={out_tar.stat().st_size:,}B | files={len(names)}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build-patch', action='store_true', help='Also create outputs/rpi4_phase1_2_patch.tar.gz')
    ap.add_argument('--patch-out', type=Path, default=EDGE_ROOT / 'outputs' / 'rpi4_phase1_2_patch.tar.gz')
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_speedscope_parsers(tmp)
        test_tcpdump_parser()
        test_lf_line_endings()
        test_live_stdin_pcap(tmp, n_pkts=1500)

    if args.build_patch:
        build_patch_tarball(args.patch_out)

    print('[VERIFY RPI4 PHASE 1-2 ALL PASS]')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
