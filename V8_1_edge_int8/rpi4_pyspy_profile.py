# -*- coding: utf-8 -*-
"""Phase 1 (RPi4) — Non-intrusive Sampling CPU Profiler using py-spy.

Runs `runtime/run.py` on the exact locked dataset (or explicit PCAPs) under
`py-spy record --format speedscope` (probing `--native` on ARM64 Linux first and
falling back gracefully to Python frames if unavailable). Parses both `sampled`
and `evented` speedscope profiles into the same 6 pipeline buckets used by
`t5_profile_breakdown.py` (`cProfile`) so the two can be compared apples-to-apples.

Outputs inside --out:
  - pyspy.speedscope.json
  - PYSPY_BREAKDOWN_REPORT.json
  - PYSPY_BREAKDOWN_REPORT.md
"""
import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

BUCKETS = [
    'PCAP Read & Parsing',
    'Protocol & Session Inspection',
    'Window Feature Extraction',
    'ONNX Neural & Early-Exit',
    'Online Drift Adaptation (AT)',
    'I/O & Orchestration',
]


def _read_rpi4_telemetry() -> dict:
    vcg = shutil.which('vcgencmd')
    temp_c = None
    throttled = None
    if vcg:
        try:
            out_t = subprocess.check_output([vcg, 'measure_temp'], text=True, stderr=subprocess.DEVNULL).strip()
            m = re.search(r'temp=([0-9]+(?:\.[0-9]+)?)', out_t)
            if m:
                temp_c = float(m.group(1))
        except Exception:
            pass
        try:
            out_th = subprocess.check_output([vcg, 'get_throttled'], text=True, stderr=subprocess.DEVNULL).strip()
            if '=' in out_th:
                throttled = out_th.split('=', 1)[1].strip()
        except Exception:
            pass
    return {'temp_c': temp_c, 'throttled': throttled}


def _direct_bucket(filename: str, funcname: str = '') -> str:
    p = (filename or '').replace('\\', '/').lower()
    fn = (funcname or '').lower()
    # Native C/C++ ONNX Runtime frames (libonnxruntime, Ort::, Mlas...)
    if (
        'onnxruntime' in p
        or 'libonnxruntime' in p
        or 'runtime/core/onnx_backend.py' in p
        or 'runtime/core/model.py' in p
        or 'runtime/early_exit/' in p
        or 'onnxruntime' in fn
        or fn.startswith('mlas')
        or fn.startswith('ort')
    ):
        return 'ONNX Neural & Early-Exit'
    if 'runtime/core/features.py' in p:
        return 'Window Feature Extraction'
    if (
        'runtime/io/packet_io.py' in p
        or 'runtime/core/fast_packet.py' in p
        or '/dpkt/' in p
        or 'dpkt' in fn
    ):
        return 'PCAP Read & Parsing'
    if 'runtime/protocol/' in p:
        return 'Protocol & Session Inspection'
    if 'runtime/drift/' in p:
        return 'Online Drift Adaptation (AT)'
    if (
        'runtime/run.py' in p
        or 'runtime/io/session_stream.py' in p
        or 'runtime/io/stream.py' in p
    ):
        return 'I/O & Orchestration'
    return ''


def _attribute_stack(stack_indices: list, frames: list) -> tuple:
    """Walk from leaf toward root and return (bucket, leaf_label)."""
    leaf_label = '<unknown>'
    if stack_indices:
        lf = frames[stack_indices[-1]]
        f_name = Path(lf.get('file') or '').name or (lf.get('file') or '<native>')
        leaf_label = f"{f_name}:{lf.get('line', 0)} {lf.get('name', '?')}"
    for idx in reversed(stack_indices):
        fr = frames[idx]
        b = _direct_bucket(fr.get('file', ''), fr.get('name', ''))
        if b:
            return b, leaf_label
    return 'I/O & Orchestration', leaf_label


def parse_speedscope(speedscope_path: Path) -> dict:
    """Parse speedscope JSON (both `sampled` and `evented` profiles) into 6 buckets."""
    data = json.loads(Path(speedscope_path).read_text(encoding='utf-8'))
    frames = data.get('shared', {}).get('frames', [])
    profiles = data.get('profiles', [])

    bucket_w = {b: 0.0 for b in BUCKETS}
    func_w = defaultdict(float)
    func_bucket = {}
    total_samples = 0
    profile_types = []

    for prof in profiles:
        ptype = prof.get('type', '')
        profile_types.append(ptype)
        if ptype == 'sampled':
            samples = prof.get('samples', [])
            weights = prof.get('weights')
            if not weights or len(weights) != len(samples):
                weights = [1.0] * len(samples)
            for stack, w in zip(samples, weights):
                w = float(w)
                if w <= 0.0 or not stack:
                    continue
                total_samples += 1
                bk, lbl = _attribute_stack(stack, frames)
                bucket_w[bk] += w
                func_w[lbl] += w
                func_bucket[lbl] = bk
        elif ptype == 'evented':
            events = prof.get('events', [])
            stack = []
            prev_at = None
            for ev in events:
                at = float(ev.get('at', 0.0))
                if prev_at is not None and stack and at > prev_at:
                    dt = at - prev_at
                    total_samples += 1
                    bk, lbl = _attribute_stack(stack, frames)
                    bucket_w[bk] += dt
                    func_w[lbl] += dt
                    func_bucket[lbl] = bk
                et = ev.get('type')
                if et == 'O':
                    stack.append(int(ev['frame']))
                elif et == 'C' and stack:
                    stack.pop()
                prev_at = at

    total_w = sum(bucket_w.values())
    if total_w > 0.0:
        buckets_pct = {b: round((v / total_w) * 100.0, 4) for b, v in bucket_w.items()}
    else:
        buckets_pct = {b: 0.0 for b in BUCKETS}

    top_funcs = []
    for lbl, w in sorted(func_w.items(), key=lambda kv: kv[1], reverse=True)[:15]:
        top_funcs.append({
            'function': lbl,
            'bucket': func_bucket.get(lbl, 'I/O & Orchestration'),
            'weight': round(w, 6),
            'pct': round((w / total_w * 100.0) if total_w > 0.0 else 0.0, 4),
        })

    return {
        'profile_types': sorted(set(profile_types)),
        'num_profiles': len(profiles),
        'total_samples': int(total_samples),
        'total_weight': round(total_w, 6),
        'buckets_weights': {b: round(v, 6) for b, v in bucket_w.items()},
        'buckets_pct': buckets_pct,
        'top_functions': top_funcs,
    }


def _find_pyspy() -> str:
    found = shutil.which('py-spy')
    if found:
        return found
    sibling = Path(sys.executable).parent / ('py-spy.exe' if sys.platform == 'win32' else 'py-spy')
    if sibling.is_file():
        return str(sibling)
    return ''


def _probe_native_flag(pyspy_bin: str) -> bool:
    """Test whether `py-spy --native` works cleanly on the current OS/kernel/CPU."""
    try:
        with tempfile.TemporaryDirectory() as td:
            out_tmp = Path(td) / 'probe.json'
            cmd = [
                pyspy_bin, 'record', '--native', '--rate', '50', '--format', 'speedscope',
                '-o', str(out_tmp), '--',
                sys.executable, '-c', 'import time; s=0\nfor i in range(200000): s+=i\ntime.sleep(0.2)',
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            return res.returncode == 0 and out_tmp.is_file() and out_tmp.stat().st_size > 20
    except Exception:
        return False


def _resolve_pcaps(args) -> tuple:
    lock_meta = None
    if args.lock_dir is not None:
        from t5_rpi4_ablation import verify_locked_dataset
        lock_doc = verify_locked_dataset(args.lock_dir.resolve())
        pcaps = [Path(e['file']) for e in lock_doc['inputs_pcaps']]
        lock_meta = {
            'lock_dir': str(args.lock_dir.resolve()),
            'created_at_utc': lock_doc.get('created_at_utc'),
            'total_packets': lock_doc.get('total_packets'),
            'pcap_count': len(pcaps),
        }
        return pcaps, lock_meta
    if args.pcap:
        pcaps = [p.resolve() for p in args.pcap]
        for p in pcaps:
            if not p.is_file():
                raise FileNotFoundError(f'PCAP not found: {p}')
        return pcaps, None
    raise ValueError('Either --lock-dir or --pcap is required (unless --parse-only is given).')


def _render_markdown(report: dict) -> str:
    lines = [
        '# Báo cáo Phase 1 — Phân rã CPU bằng `py-spy` (Raspberry Pi 4)',
        '',
        f'- **Thời điểm:** `{report["evaluated_at_utc"]}`',
        f'- **Cấu hình:** `{report["precision"]}`, `ort_threads={report["ort_threads"]}`, `at_v2={report["at_v2"]}`, `rate={report["sample_rate_hz"]} Hz`, `native_mode={report["native_mode"]}`',
        f'- **Quy mô:** `{report["packets_emitted"]:,}` gói | `processing_seconds={report["processing_seconds"]:.2f}s` | `throughput={report["throughput_pkt_s"]:.1f} pkt/s` | `peak_rss={report["peak_rss_mb"]:.2f} MB`',
        f'- **Tổng mẫu stack:** `{report["total_samples"]:,}` (profile types: `{report["profile_types"]}`)',
        f'- **Telemetry trước/sau:** temp `{report["telemetry_before"].get("temp_c")}°C` → `{report["telemetry_after"].get("temp_c")}°C`, throttled `{report["telemetry_after"].get("throttled")}`',
        '',
        '## 1. Tỷ trọng CPU theo 6 thành phần Pipeline',
        '',
        '| Thành phần Pipeline | Weight | Tỷ trọng (%) |',
        '|---|---:|---:|',
    ]
    for b, pct in sorted(report['buckets_pct'].items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f'| {b} | {report["buckets_weights"][b]:,.2f} | {pct:.2f}% |')
    lines.extend([
        '',
        '## 2. Top 15 Hotspot (leaf frames)',
        '',
        '| # | Hàm / Frame | Nhóm | Weight | Tỷ trọng (%) |',
        '|---:|---|---|---:|---:|',
    ])
    for i, fn in enumerate(report['top_functions'], 1):
        lines.append(f'| {i} | `{fn["function"]}` | {fn["bucket"]} | {fn["weight"]:,.2f} | {fn["pct"]:.2f}% |')
    return '\n'.join(lines) + '\n'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock-dir', type=Path, default=None, help='Locked dataset directory containing LOCK.json')
    ap.add_argument('--pcap', nargs='+', type=Path, default=None, help='Explicit PCAP files (alternative to --lock-dir)')
    ap.add_argument('--out', type=Path, required=True, help='Fresh output directory')
    ap.add_argument('--precision', default='int8_ptq_mixed', help='ONNX precision (default: int8_ptq_mixed)')
    ap.add_argument('--ort-threads', type=int, default=1)
    ap.add_argument('--rate', type=int, default=100, help='py-spy sampling rate in Hz (default: 100)')
    ap.add_argument('--limit-per-file', type=int, default=0, help='0 = full dataset')
    ap.add_argument('--at-v2', action='store_true', help='Enable V8.5.3 --at-v2 mode')
    ap.add_argument('--max-packets', type=int, default=None)
    ap.add_argument('--max-buffer-seconds', type=float, default=None)
    ap.add_argument('--no-native-probe', action='store_true', help='Skip probing py-spy --native')
    ap.add_argument('--parse-only', type=Path, default=None, help='Parse an existing speedscope.json without re-running')
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.parse_only is not None:
        parsed = parse_speedscope(args.parse_only.resolve())
        report = {
            'evaluated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'mode': 'parse_only',
            'speedscope_file': str(args.parse_only.resolve()),
            'precision': args.precision,
            'ort_threads': int(args.ort_threads),
            'at_v2': bool(args.at_v2),
            'sample_rate_hz': int(args.rate),
            'native_mode': None,
            'packets_emitted': 0,
            'processing_seconds': 0.0,
            'throughput_pkt_s': 0.0,
            'peak_rss_mb': 0.0,
            'telemetry_before': {},
            'telemetry_after': {},
            **parsed,
        }
        (out_dir / 'PYSPY_BREAKDOWN_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        (out_dir / 'PYSPY_BREAKDOWN_REPORT.md').write_text(_render_markdown(report), encoding='utf-8')
        print(f'[PYSPY PARSE-ONLY DONE] samples={report["total_samples"]} -> {out_dir / "PYSPY_BREAKDOWN_REPORT.md"}')
        return 0

    pyspy_bin = _find_pyspy()
    if not pyspy_bin:
        print(f'[FAIL] py-spy not found. Install with: {sys.executable} -m pip install py-spy', file=sys.stderr)
        return 2

    pcaps, lock_meta = _resolve_pcaps(args)
    native_mode = False if args.no_native_probe else _probe_native_flag(pyspy_bin)

    run_out = out_dir / 'profiled_run_tmp'
    if run_out.exists():
        shutil.rmtree(run_out)
    speedscope_path = out_dir / 'pyspy.speedscope.json'

    run_cmd = [
        sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'),
        '--precision', args.precision,
        '--ort-threads', str(int(args.ort_threads)),
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
        '--early-session-alerts', '--preserve-unverified-source-alerts',
        '--early-probe-policy', 'event',
        '--freeze-marker', str(EDGE_ROOT / 'STOP_REQUESTED.json'),
        '--pcap', *[str(p) for p in pcaps],
        '--out', str(run_out),
    ]
    if args.limit_per_file > 0:
        run_cmd.extend(['--limit-per-file', str(int(args.limit_per_file))])
    if args.at_v2:
        run_cmd.append('--at-v2')
    if args.max_packets is not None:
        run_cmd.extend(['--max-packets', str(int(args.max_packets))])
    if args.max_buffer_seconds is not None:
        run_cmd.extend(['--max-buffer-seconds', str(float(args.max_buffer_seconds))])

    pyspy_cmd = [
        pyspy_bin, 'record',
        '--rate', str(int(args.rate)),
        '--format', 'speedscope',
        '-o', str(speedscope_path),
    ]
    if native_mode:
        pyspy_cmd.append('--native')
    pyspy_cmd.extend(['--', *run_cmd])

    tel_before = _read_rpi4_telemetry()
    print(f'[PYSPY] Starting (native_mode={native_mode}, rate={args.rate}Hz, precision={args.precision}, pcaps={len(pcaps)})...', flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(pyspy_cmd)
    wall_s = time.perf_counter() - t0
    tel_after = _read_rpi4_telemetry()

    if proc.returncode != 0:
        print(f'[FAIL] py-spy exited with code {proc.returncode}', file=sys.stderr)
        return proc.returncode
    if not speedscope_path.is_file():
        print(f'[FAIL] Missing speedscope output: {speedscope_path}', file=sys.stderr)
        return 3

    summary_path = run_out / 'summary.json'
    if not summary_path.is_file():
        print(f'[FAIL] Missing runtime summary.json: {summary_path}', file=sys.stderr)
        return 4
    summary = json.loads(summary_path.read_text(encoding='utf-8'))

    parsed = parse_speedscope(speedscope_path)
    pkts = int(summary.get('packets_emitted', 0))
    proc_s = float(summary.get('processing_seconds', wall_s))
    report = {
        'evaluated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'mode': 'live_pyspy_record',
        'lock_meta': lock_meta,
        'speedscope_file': str(speedscope_path),
        'pyspy_command': pyspy_cmd,
        'precision': args.precision,
        'ort_threads': int(args.ort_threads),
        'at_v2': bool(args.at_v2),
        'max_packets': args.max_packets,
        'max_buffer_seconds': args.max_buffer_seconds,
        'limit_per_file': int(args.limit_per_file),
        'sample_rate_hz': int(args.rate),
        'native_mode': native_mode,
        'packets_emitted': pkts,
        'processing_seconds': round(proc_s, 4),
        'wall_seconds_with_pyspy': round(wall_s, 4),
        'throughput_pkt_s': round(pkts / max(1e-9, proc_s), 2),
        'peak_rss_mb': float(summary.get('peak_rss_mb', 0.0) or 0.0),
        'early_exit_rate': float(summary.get('early_exit_packets', 0)) / max(1, pkts),
        'reference_updates': int(summary.get('reference_updates', 0)),
        'rollbacks': int(summary.get('rollbacks', 0)),
        'telemetry_before': tel_before,
        'telemetry_after': tel_after,
        **parsed,
    }
    (out_dir / 'PYSPY_BREAKDOWN_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'PYSPY_BREAKDOWN_REPORT.md').write_text(_render_markdown(report), encoding='utf-8')

    # Clean large per-packet CSV temporary output while keeping summary copy
    shutil.copy2(str(summary_path), str(out_dir / 'run_summary.json'))
    shutil.rmtree(run_out, ignore_errors=True)

    print(
        f'[PYSPY DONE] pkts={pkts:,} | proc={proc_s:.2f}s ({report["throughput_pkt_s"]:.1f} pkt/s) | '
        f'samples={report["total_samples"]:,} | native={native_mode} | saved={out_dir / "PYSPY_BREAKDOWN_REPORT.md"}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
