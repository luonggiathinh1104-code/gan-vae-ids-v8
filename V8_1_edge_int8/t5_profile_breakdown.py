# -*- coding: utf-8 -*-
"""T5.3 CPU Time Breakdown Profiler (Hình 4: PCAP/Protocol/Features/ONNX/AT/I&O).

Profiles `runtime/run.py` in-process using `cProfile` (zero code perturbation), walks
caller links so C-extension/NumPy/SciPy/ORT time attributes cleanly to its calling
subsystem, and writes JSON, Markdown, raw `.prof`, and 300-DPI bar charts.
"""
import argparse
import cProfile
import datetime
import json
import pstats
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from t5_rpi4_ablation import read_rpi4_telemetry

BUCKETS = [
    'PCAP Read & Parsing',
    'Protocol & Session Inspection',
    'Window Feature Extraction',
    'ONNX Neural & Early-Exit',
    'Online Drift Adaptation (AT)',
    'I/O & Orchestration',
]


def _direct_bucket(filename: str) -> str:
    p = filename.replace('\\', '/').lower()
    if 'onnxruntime' in p or 'runtime/core/onnx_backend.py' in p or 'runtime/core/model.py' in p or 'runtime/early_exit/' in p:
        return 'ONNX Neural & Early-Exit'
    if 'runtime/core/features.py' in p:
        return 'Window Feature Extraction'
    if 'runtime/io/packet_io.py' in p or 'runtime/core/fast_packet.py' in p or '/dpkt/' in p:
        return 'PCAP Read & Parsing'
    if 'runtime/protocol/' in p:
        return 'Protocol & Session Inspection'
    if 'runtime/drift/' in p:
        return 'Online Drift Adaptation (AT)'
    if 'runtime/run.py' in p or 'runtime/io/session_stream.py' in p or 'runtime/io/stream.py' in p:
        return 'I/O & Orchestration'
    return ''


def aggregate_cprofile(prof: cProfile.Profile) -> tuple:
    stats = pstats.Stats(prof).stats
    cache = {}

    def resolve_bucket(key, visiting) -> str:
        if key in cache:
            return cache[key]
        direct = _direct_bucket(key[0])
        if direct:
            cache[key] = direct
            return direct
        entry = stats.get(key)
        if not entry or key in visiting:
            return 'I/O & Orchestration'
        visiting.add(key)
        callers = entry[4]
        best_bucket = 'I/O & Orchestration'
        # Attribute leaf C/library frames to the primary domain caller weighted by cumulative time
        ranked = sorted(callers.items(), key=lambda kv: kv[1][3], reverse=True)
        for caller_key, _ in ranked:
            b = resolve_bucket(caller_key, visiting)
            if b:
                best_bucket = b
                break
        visiting.remove(key)
        cache[key] = best_bucket
        return best_bucket

    bucket_s = {b: 0.0 for b in BUCKETS}
    func_rows = []
    for key, (cc, nc, tt, ct, callers) in stats.items():
        b = resolve_bucket(key, set())
        if b not in bucket_s:
            b = 'I/O & Orchestration'
        bucket_s[b] += float(tt)
        if tt > 0.0:
            func_rows.append((float(tt), key[0], key[1], key[2], b))

    total_s = sum(bucket_s.values())
    func_rows.sort(reverse=True)
    top_funcs = [
        {'tottime_s': t, 'pct': (t / total_s * 100.0) if total_s > 0 else 0.0, 'file': fn, 'line': ln, 'func': fc, 'bucket': bk}
        for t, fn, ln, fc, bk in func_rows[:25]
    ]
    return bucket_s, total_s, top_funcs


def plot_breakdown(bucket_s: dict, total_s: float, summary: dict, png_path: Path, pdf_path: Path) -> None:
    items = sorted(bucket_s.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    pcts = [(v / total_s * 100.0) if total_s > 0 else 0.0 for v in vals]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    y = np.arange(len(labels))
    bars = ax.barh(y, pcts, color='#2b6cb0', alpha=0.88)
    for bar, sec, pct in zip(bars, vals, pcts):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f'{pct:.1f}% ({sec:.2f}s)', va='center', fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, max(pcts + [10.0]) * 1.24)
    ax.set_xlabel('Share of Profiled CPU Time (%)')
    pkts = summary.get('packets_emitted', 0)
    ax.set_title(f'T5.3 Pipeline CPU Breakdown ({summary.get("precision")}, {pkts:,} pkts, total={total_s:.2f}s)')
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)


def render_markdown(report: dict) -> str:
    lines = [
        '# Báo cáo T5.3 — Phân rã Thời gian Xử lý trên CPU (Hình 4)',
        '',
        f'- **Thời điểm:** `{report["evaluated_at_utc"]}`',
        f'- **Cấu hình:** `{report["precision"]}`, `ort_threads={report["ort_threads"]}`, `conformal_eefp={report["conformal_eefp"]}`, `packets={report["packets_emitted"]:,}`',
        f'- **Tổng thời gian đo (`cProfile`):** `{report["total_profiled_seconds"]:.3f}s` (`{report["throughput_pkt_s"]:.1f} pkt/s`)',
        '',
        '## 1. Tỷ trọng Thời gian theo 6 Thành phần',
        '',
        '| Thành phần Pipeline | Thời gian (s) | Tỷ trọng (%) |',
        '|---|---:|---:|',
    ]
    for b, sec in sorted(report['buckets_seconds'].items(), key=lambda kv: kv[1], reverse=True):
        pct = report['buckets_pct'][b]
        lines.append(f'| {b} | {sec:.3f} | {pct:.2f}% |')
    lines.extend([
        '',
        '## 2. Top 10 Hàm tiêu tốn Thời gian Nhất (`tottime`)',
        '',
        '| # | Hàm | Nhóm | `tottime` (s) | Tỷ trọng (%) |',
        '|---:|---|---|---:|---:|',
    ])
    for idx, fn in enumerate(report['top_functions'][:10], 1):
        short_file = Path(fn['file']).name if fn['file'] not in ('~', '') else fn['file']
        lines.append(f'| {idx} | `{short_file}:{fn["line"]} {fn["func"]}` | {fn["bucket"]} | {fn["tottime_s"]:.3f} | {fn["pct"]:.2f}% |')
    return '\n'.join(lines) + '\n'


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pcap', nargs='+', type=Path, required=True)
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 't5_profile')
    p.add_argument('--limit-per-file', type=int, default=50000)
    p.add_argument('--precision', default='int8_ptq_mixed')
    p.add_argument('--ort-threads', type=int, default=1)
    p.add_argument('--no-conformal-eefp', action='store_true')
    p.add_argument('--no-adaptive-behavior', action='store_true')
    p.add_argument('--no-continuous-stream', action='store_true')
    args = p.parse_args()

    out_dir = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_out = out_dir / 'profiled_run'

    argv = [
        str(EDGE_ROOT / 'runtime' / 'run.py'),
        '--precision', args.precision,
        '--ort-threads', str(args.ort_threads),
        '--pcap', *[str(p.resolve()) for p in args.pcap],
        '--out', str(run_out),
        '--early-session-alerts', '--preserve-unverified-source-alerts',
        '--early-probe-policy', 'event',
        '--freeze-marker', str(EDGE_ROOT / 'STOP_REQUESTED.json'),
    ]
    if args.limit_per_file > 0:
        argv.extend(['--limit-per-file', str(args.limit_per_file)])
    if not args.no_conformal_eefp:
        argv.append('--conformal-eefp')
    if not args.no_adaptive_behavior:
        argv.append('--adaptive-behavior')
    if not args.no_continuous_stream:
        argv.append('--continuous-stream')

    import runtime.run as run_mod
    old_argv = sys.argv
    prof = cProfile.Profile()
    try:
        sys.argv = argv
        prof.enable()
        run_mod.main()
        prof.disable()
    finally:
        sys.argv = old_argv

    prof.dump_stats(str(out_dir / 'raw_profile.prof'))
    summary = json.loads((run_out / 'summary.json').read_text(encoding='utf-8'))
    bucket_s, total_s, top_funcs = aggregate_cprofile(prof)
    buckets_pct = {b: (v / total_s * 100.0) if total_s > 0 else 0.0 for b, v in bucket_s.items()}

    png_path = out_dir / 'T5_PROFILE_BREAKDOWN.png'
    pdf_path = out_dir / 'T5_PROFILE_BREAKDOWN.pdf'
    plot_breakdown(bucket_s, total_s, summary, png_path, pdf_path)

    pkts = int(summary.get('packets_emitted', 0))
    report = {
        'evaluated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'precision': args.precision,
        'ort_threads': int(args.ort_threads),
        'conformal_eefp': not args.no_conformal_eefp,
        'adaptive_behavior': not args.no_adaptive_behavior,
        'continuous_stream': not args.no_continuous_stream,
        'limit_per_file': int(args.limit_per_file),
        'packets_emitted': pkts,
        'processing_seconds': float(summary.get('processing_seconds', total_s)),
        'total_profiled_seconds': total_s,
        'throughput_pkt_s': pkts / max(1e-9, float(summary.get('processing_seconds', total_s))),
        'peak_rss_mb': float(summary.get('peak_rss_mb', 0.0) or 0.0),
        'telemetry': read_rpi4_telemetry(),
        'buckets_seconds': bucket_s,
        'buckets_pct': buckets_pct,
        'top_functions': top_funcs,
        'figure_png': str(png_path),
        'figure_pdf': str(pdf_path),
    }
    (out_dir / 'T5_PROFILE_BREAKDOWN.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'T5_PROFILE_BREAKDOWN.md').write_text(render_markdown(report), encoding='utf-8')
    print(f'[T5-PROFILE DONE] Saved -> {out_dir / "T5_PROFILE_BREAKDOWN.md"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
