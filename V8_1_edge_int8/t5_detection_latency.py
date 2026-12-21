# -*- coding: utf-8 -*-
"""T5.2 Real-Time Detection Latency Benchmark (p50 / p95 / p99 per Attack Type, Bảng 5).

Evaluates 3 windowing/flush configurations on the same locked dataset (T3 Conformal + AT):
  1. default_1000_30s      (--max-packets 1000 --max-buffer-seconds 30.0)
  2. realtime_256_5s_no_af (--max-packets 256  --max-buffer-seconds 5.0)
  3. realtime_256_5s_af2s  (--realtime-profile: 256 / 5.0s / adaptive-flush 2.0s)

Computes exact per-packet buffer wait (emitted_at - pkt_clock) for every true-positive packet
overall and per attack scenario, plus event-level first-alert latency from attack start_epoch.
"""
import argparse
import csv
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from t5_rpi4_ablation import (
    load_attack_events,
    read_rpi4_telemetry,
    verify_locked_dataset,
)

PROFILES = {
    'default_1000_30s': {
        'label': 'Default (1000 / 30s)',
        'flags': ['--max-packets', '1000', '--max-buffer-seconds', '30.0'],
    },
    'realtime_256_5s_no_af': {
        'label': 'Realtime w/o AF (256 / 5s)',
        'flags': ['--max-packets', '256', '--max-buffer-seconds', '5.0'],
    },
    'realtime_256_5s_af2s': {
        'label': 'Realtime + AF 2s (256 / 5s / af=2s)',
        'flags': ['--realtime-profile'],
    },
}


def _find_attack_type_by_ts(ts: float, events: list, tol: float = 0.25) -> str:
    for ev in events:
        if ev['start_epoch'] - tol <= ts <= ev['end_epoch'] + tol:
            return ev['attack_type']
    return 'attack'


def _latency_stats_ms(waits_s: np.ndarray) -> dict:
    if len(waits_s) == 0:
        return {'count': 0, 'p50_ms': None, 'p95_ms': None, 'p99_ms': None, 'mean_ms': None, 'max_ms': None}
    ms = waits_s * 1000.0
    return {
        'count': int(len(ms)),
        'p50_ms': float(np.percentile(ms, 50.0)),
        'p95_ms': float(np.percentile(ms, 95.0)),
        'p99_ms': float(np.percentile(ms, 99.0)),
        'mean_ms': float(np.mean(ms)),
        'max_ms': float(np.max(ms)),
    }


def analyze_latency_run(run_dir: Path, lock_doc: dict, pkt_labels: bytes, pkt_tids: bytes, events: list) -> dict:
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    if not summary.get('completed'):
        raise RuntimeError(f'Run {run_dir} is not completed')

    type_table = lock_doc.get('attack_type_table') or []
    n = len(pkt_labels)
    tp = fp = tn = fn = 0
    tp_waits_all = []
    waits_by_type = {}
    type_counts = {}
    first_alert_by_event = {}

    prev_fi = None
    first_ts = None
    clock_base = 0.0
    watermark = 0.0

    with (run_dir / 'predictions.csv').open('r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        hdr = next(reader)
        i_pkt = hdr.index('global_packet_index')
        i_fi = hdr.index('input_file_index')
        i_ts = hdr.index('epoch_time')
        i_pred = hdr.index('operational_attack')
        i_emit = hdr.index('emitted_at')

        for row in reader:
            gi = int(row[i_pkt])
            fi = int(row[i_fi])
            epoch_ts = float(row[i_ts])
            emitted_at = float(row[i_emit])
            pred = 1 if int(row[i_pred]) == 1 else 0
            y = pkt_labels[gi]

            if prev_fi is None:
                prev_fi = fi
                first_ts = epoch_ts
            elif fi != prev_fi:
                clock_base = watermark + 1e-6
                first_ts = epoch_ts
                prev_fi = fi

            pkt_clock = max(watermark, clock_base + max(0.0, epoch_ts - first_ts))
            watermark = pkt_clock
            wait_s = max(0.0, emitted_at - pkt_clock)

            if y == 1 and pred == 1:
                tp += 1
            elif y == 0 and pred == 1:
                fp += 1
            elif y == 0 and pred == 0:
                tn += 1
            else:
                fn += 1

            if y == 1:
                if pkt_tids is not None and type_table and 0 < pkt_tids[gi] <= len(type_table):
                    atype = type_table[pkt_tids[gi] - 1]
                else:
                    atype = _find_attack_type_by_ts(epoch_ts, events)
                c = type_counts.setdefault(atype, [0, 0])
                c[1] += 1
                if pred == 1:
                    c[0] += 1
                    tp_waits_all.append(wait_s)
                    waits_by_type.setdefault(atype, []).append(wait_s)
                    emit_epoch = epoch_ts + wait_s
                    for ev in events:
                        if ev['attack_type'] == atype and epoch_ts >= ev['start_epoch'] - 0.25 and epoch_ts <= ev['end_epoch'] + 10.0:
                            eid = str(ev['attack_id'])
                            lat = max(0.0, emit_epoch - ev['start_epoch'])
                            if eid not in first_alert_by_event or lat < first_alert_by_event[eid][1]:
                                first_alert_by_event[eid] = (atype, lat)

    if tp + fp + tn + fn != n:
        raise RuntimeError(f'Row count mismatch in {run_dir}: {tp+fp+tn+fn} != {n}')

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    per_attack = {}
    for atype in sorted(type_counts):
        t_tp, t_tot = type_counts[atype]
        stats = _latency_stats_ms(np.asarray(waits_by_type.get(atype, []), dtype=np.float64))
        ev_lats = [lat for t, lat in first_alert_by_event.values() if t == atype]
        stats['tp'] = t_tp
        stats['total'] = t_tot
        stats['recall'] = t_tp / max(1, t_tot)
        stats['first_alert_median_s'] = float(np.median(ev_lats)) if ev_lats else None
        per_attack[atype] = stats

    proc_s = float(summary['processing_seconds'])
    return {
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
        'total_packets': n,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'fpr': fpr,
        'early_exit_rate': float(summary.get('early_exit_packets', 0)) / max(1, n),
        'adaptive_flushes': int(summary.get('adaptive_flushes', 0)),
        'timeouts': int(summary.get('timeouts', 0)),
        'windows': int(summary.get('windows', 0)),
        'processing_seconds': proc_s,
        'throughput_pkt_s': n / max(1e-9, proc_s),
        'peak_rss_mb': float(summary.get('peak_rss_mb', 0.0) or 0.0),
        'overall_tp_latency': _latency_stats_ms(np.asarray(tp_waits_all, dtype=np.float64)),
        'per_attack': per_attack,
    }


def plot_latency_chart(results: dict, png_path: Path, pdf_path: Path) -> None:
    prof_keys = list(results.keys())
    all_attacks = sorted({a for p in prof_keys for a in results[p]['per_attack'].keys()})
    if not all_attacks:
        return
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(all_attacks))
    w = 0.25
    colors = ['#6c757d', '#1f77b4', '#2ca02c']
    for idx, pk in enumerate(prof_keys):
        p95_vals = [(results[pk]['per_attack'].get(a, {}).get('p95_ms') or 0.0) / 1000.0 for a in all_attacks]
        ax.bar(x + (idx - (len(prof_keys) - 1) / 2) * w, p95_vals, width=w, label=PROFILES[pk]['label'], color=colors[idx % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(all_attacks, rotation=25, ha='right', fontsize=9)
    ax.set_ylabel('p95 Detection Latency (seconds)')
    ax.set_title('T5.2 Per-Attack p95 Detection Latency: Default vs. Realtime Profiles')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)


def render_markdown(report: dict) -> str:
    lines = [
        '# Báo cáo T5.2 — Độ trễ Phát hiện Thời gian Thực (p50 / p95 / p99 theo từng Kịch bản, Bảng 5)',
        '',
        f'- **Thời điểm:** `{report["evaluated_at_utc"]}`',
        f'- **Tập kiểm định:** `{report["lock_dir"]}` (`{report["total_packets"]:,}` gói, precision=`{report["precision"]}`)',
        '',
        '## 1. Tổng quan 3 Cấu hình Cửa sổ / Xả Sớm',
        '',
        '| Cấu hình | Precision | Recall | F1 | FPR | EE% | Adaptive Flushes | p50 (ms) | p95 (ms) | p99 (ms) | Speed (pkt/s) | Peak RSS (MB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for pk, res in report['profiles'].items():
        lat = res['overall_tp_latency']
        p50 = f'{lat["p50_ms"]:.1f}' if lat['p50_ms'] is not None else 'N/A'
        p95 = f'{lat["p95_ms"]:.1f}' if lat['p95_ms'] is not None else 'N/A'
        p99 = f'{lat["p99_ms"]:.1f}' if lat['p99_ms'] is not None else 'N/A'
        lines.append(
            f'| `{pk}` | {res["precision"]*100:.3f}% | {res["recall"]*100:.3f}% | {res["f1"]*100:.3f}% | '
            f'{res["fpr"]*100:.3f}% | {res["early_exit_rate"]*100:.2f}% | {res["adaptive_flushes"]:,} | '
            f'{p50} | {p95} | {p99} | {res["throughput_pkt_s"]:.1f} | {res["peak_rss_mb"]:.2f} |'
        )
    lines.extend([
        '',
        '## 2. Độ trễ Phát hiện & Recall theo Từng Kịch bản Tấn công',
        '',
        '| Kịch bản | Cấu hình | Recall (TP/Tổng) | p50 (ms) | p95 (ms) | p99 (ms) | First Alert (s) |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    first_prof = next(iter(report['profiles'].values()))
    for atype in sorted(first_prof['per_attack'].keys()):
        for pk, res in report['profiles'].items():
            st = res['per_attack'].get(atype)
            if not st:
                continue
            p50 = f'{st["p50_ms"]:.1f}' if st['p50_ms'] is not None else 'N/A'
            p95 = f'{st["p95_ms"]:.1f}' if st['p95_ms'] is not None else 'N/A'
            p99 = f'{st["p99_ms"]:.1f}' if st['p99_ms'] is not None else 'N/A'
            fa = f'{st["first_alert_median_s"]:.2f}' if st['first_alert_median_s'] is not None else 'N/A'
            lines.append(
                f'| `{atype}` | `{pk}` | {st["recall"]*100:.3f}% ({st["tp"]:,}/{st["total"]:,}) | {p50} | {p95} | {p99} | {fa} |'
            )
    return '\n'.join(lines) + '\n'


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 't5_latency')
    p.add_argument('--precision', default='int8_ptq_mixed')
    p.add_argument('--ort-threads', type=int, default=1)
    p.add_argument('--existing-default-run', type=Path, default=None,
                   help='Optional completed run dir for default_1000_30s to skip re-running it')
    args = p.parse_args()

    out_dir = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lock_dir = args.lock_dir.resolve()
    lock_doc = verify_locked_dataset(lock_dir)
    resolved_log = Path(lock_doc['_resolved_attack_log']) if lock_doc.get('_resolved_attack_log') else None
    events = load_attack_events(resolved_log)
    pkt_labels = (lock_dir / 'packet_labels.u8').read_bytes()
    tid_path = lock_dir / 'packet_type_ids.u8'
    pkt_tids = tid_path.read_bytes() if (lock_doc.get('artifacts', {}).get('packet_type_ids.u8') and tid_path.is_file()) else None
    pcap_paths = [entry['file'] for entry in lock_doc['inputs_pcaps']]
    run_entry = EDGE_ROOT / 'run_v8_edge.py'

    results = {}
    for pk, spec in PROFILES.items():
        run_out = out_dir / f'run_{pk}'
        if pk == 'default_1000_30s' and args.existing_default_run is not None:
            ex = args.existing_default_run.resolve()
            if (ex / 'summary.json').is_file() and (ex / 'predictions.csv').is_file():
                s = json.loads((ex / 'summary.json').read_text(encoding='utf-8'))
                if s.get('completed') and int(s.get('packets_emitted', -1)) == int(lock_doc['total_packets']):
                    print(f'[T5-LATENCY] Reusing completed default run: {ex}', flush=True)
                    run_out = ex
        if not (run_out / 'summary.json').is_file():
            print(f'[T5-LATENCY] Running {pk} ({spec["flags"]})...', flush=True)
            subprocess.check_call([
                sys.executable, str(run_entry),
                '--precision', args.precision,
                '--ort-threads', str(args.ort_threads),
                '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
                *spec['flags'],
                '--pcap', *pcap_paths,
                '--out', str(run_out),
            ], stdout=subprocess.DEVNULL)
        results[pk] = analyze_latency_run(run_out, lock_doc, pkt_labels, pkt_tids, events)
        lat = results[pk]['overall_tp_latency']
        print(
            f'  [{pk}] F1={results[pk]["f1"]*100:.3f}% FPR={results[pk]["fpr"]*100:.3f}% '
            f'p50={lat["p50_ms"]:.1f}ms p95={lat["p95_ms"]:.1f}ms p99={lat["p99_ms"]:.1f}ms',
            flush=True,
        )

    png_path = out_dir / 'T5_LATENCY_BY_ATTACK.png'
    pdf_path = out_dir / 'T5_LATENCY_BY_ATTACK.pdf'
    plot_latency_chart(results, png_path, pdf_path)

    report = {
        'evaluated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'lock_dir': str(lock_dir),
        'total_packets': int(lock_doc['total_packets']),
        'precision': args.precision,
        'ort_threads': int(args.ort_threads),
        'telemetry': read_rpi4_telemetry(),
        'profiles': results,
        'figure_png': str(png_path),
        'figure_pdf': str(pdf_path),
    }
    (out_dir / 'T5_LATENCY_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'T5_LATENCY_REPORT.md').write_text(render_markdown(report), encoding='utf-8')
    print(f'[T5-LATENCY DONE] Saved -> {out_dir / "T5_LATENCY_REPORT.md"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
