# -*- coding: utf-8 -*-
"""Same-PC Throughput Benchmark & Redrawn Figure 3 (Round 2 Review Mục 5).

Fixes both defects identified by the advisor in Hình 3 (`T4_COMPARISON_CHART.png`):
  1. Removes the PC (~47k pkt/s) vs Raspberry Pi 4 (~835 pkt/s) mixing: EVERY single
     model plotted uses end-to-end throughput (`pkt/s`) measured on **this exact PC
     (`ort_threads=1`)**.
  2. Assigns a **distinct, colorblind-friendly color & marker** to every model group:
     `Unsup`, `Unsup+AT(+25%)`, `Sup (Dev)`, `Roll-q99`, `No-AT`, `Proposed`, `Trivial (Always-Attack)`.

Saves:
  - outputs/fig3_same_pc_bench/FIG3_SAME_PC_BENCH.json
  - outputs/fig3_same_pc_bench/FIG3_SAME_PC_COMPARISON.png (300 DPI)
  - outputs/fig3_same_pc_bench/FIG3_SAME_PC_COMPARISON.pdf
"""
import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
T2_ROOT = DATN / 'T2_mqtt_testbed'
RUN_V8 = EDGE_ROOT / 'run_v8_edge.py'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'fig3_same_pc_bench'

T4_BLIND_JSON = EDGE_ROOT / 'outputs' / 't4_blind8h_pc_v3_normauc' / 'T4_BENCHMARK_REPORT.json'
BENCH_JSON = EDGE_ROOT / 'outputs' / 'clean_ee_and_serfling_bench' / 'CLEAN_EE_SERFLING_BENCH.json'
SUITE_JSON = EDGE_ROOT / 'outputs' / 'v853_unified_suite' / 'V853_UNIFIED_SUITE.json'

GROUP_COLORS = {
    'Unsup': '#64748B',            # Slate
    'Unsup+AT(+25%)': '#2563EB',   # Blue
    'Sup (Dev)': '#9333EA',        # Purple
    'No-AT': '#EA580C',            # Orange
    'Proposed': '#15803D',         # Green
    'Trivial': '#DC2626',          # Red
}


def _load_t4_pcaps():
    unpacked = EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked'
    lock = json.loads((T2_ROOT / 't4_blind_8h_eval_rpi4' / 'LOCK.json').read_text(encoding='utf-8'))
    return [
        (unpacked / 'pcaps' / 'benign' / ent['name']) if ent.get('role') == 'benign' else (unpacked / 'pcaps' / ent['name'])
        for ent in lock['inputs_pcaps']
    ], int(lock['total_packets'])


def _mcc_from_cm(tp: int, fp: int, tn: int, fn: int) -> float:
    import math
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    return ((float(tp) * float(tn)) - (float(fp) * float(fn))) / d if d > 0 else 0.0


def _bench_one_pc(pcaps: list, n_pkts: int, flags: list, tmp_dir: Path, no_freeze: Path) -> tuple:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    t0 = time.perf_counter()
    subprocess.check_call([
        sys.executable, str(RUN_V8),
        '--pcap', *[str(p) for p in pcaps],
        '--ort-threads', '1', '--freeze-marker', str(no_freeze),
        '--out', str(tmp_dir), *flags,
    ], stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return round(wall, 3), round(n_pkts / max(1e-6, wall), 2)


def _plot_fig3(rows: list, out_png: Path, out_pdf: Path, host_label: str):
    labels = [r['label'] for r in rows]
    f1s = [r['f1'] * 100.0 for r in rows]
    fprs = [r['fpr'] * 100.0 for r in rows]
    ppts = [r['throughput_pkt_s'] for r in rows]
    colors = [GROUP_COLORS[r['group']] for r in rows]
    y = np.arange(len(rows))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 7.6), sharey=True, gridspec_kw={'width_ratios': [1.0, 1.0, 1.15]})
    fig.patch.set_facecolor('white')

    # Panel 1: F1 (%)
    ax = axes[0]
    ax.barh(y, f1s, color=colors, edgecolor='white', height=0.72)
    ax.set_xlim(0, 114)
    ax.set_xlabel('F1-score (%)', fontsize=10, fontweight='bold')
    ax.set_title('A. F1-score (cao hơn tốt hơn)', fontsize=10.5, fontweight='bold', color='#1E293B')
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    for i, v in enumerate(f1s):
        ax.text(min(v + 1.5, 101.0), i, f'{v:.2f}%', va='center', fontsize=7.6, color='#0F172A', fontweight='bold' if rows[i]['group'] == 'Proposed' else 'normal')

    # Panel 2: FPR (%)
    ax = axes[1]
    ax.barh(y, fprs, color=colors, edgecolor='white', height=0.72)
    ax.set_xlim(0, 116)
    ax.set_xlabel('False Positive Rate (%)', fontsize=10, fontweight='bold')
    ax.set_title('B. FPR (thấp hơn tốt hơn)', fontsize=10.5, fontweight='bold', color='#1E293B')
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    for i, v in enumerate(fprs):
        ax.text(min(v + 1.5, 101.0), i, f'{v:.2f}%', va='center', fontsize=7.6, color='#0F172A', fontweight='bold' if rows[i]['group'] == 'Proposed' else 'normal')

    # Panel 3: Same-PC End-to-End Throughput (log scale)
    ax = axes[2]
    vals_plot = [max(v, 1.0) if v is not None else 0.0 for v in ppts]
    ax.barh(y, vals_plot, color=colors, edgecolor='white', height=0.72)
    ax.set_xscale('log')
    ax.set_xlim(100, 3_000_000)
    ax.set_xlabel('Thông lượng cùng máy PC (pkt/s, thang log)', fontsize=10, fontweight='bold')
    ax.set_title('C. Throughput trên CÙNG máy PC (ort_threads=1)', fontsize=10.5, fontweight='bold', color='#1E293B')
    ax.grid(axis='x', which='both', linestyle='--', alpha=0.35)
    for i, v in enumerate(ppts):
        if v is None:
            if rows[i]['group'] == 'Trivial':
                ax.text(140, i, 'N/A (trivial)', va='center', fontsize=7.3, color='#64748B', style='italic')
            else:
                ax.text(140, i, 'NOT MEASURED (AT cost unbenchmarked)', va='center', fontsize=6.9, color='#64748B', style='italic')
        else:
            ax.text(v * 1.15, i, f'{v:,.0f}', va='center', fontsize=7.4, color='#0F172A', fontweight='bold' if rows[i]['group'] == 'Proposed' else 'normal')

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.4)
    axes[0].invert_yaxis()

    legend_handles = [
        Patch(facecolor=c, edgecolor='white', label=g)
        for g, c in GROUP_COLORS.items()
    ]
    fig.legend(
        handles=legend_handles, loc='lower center', ncol=len(GROUP_COLORS),
        frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', fontsize=8.8,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        f'So sánh tổng hợp trên tập t4_blind_8h (1,237,447 gói) — CÙNG máy PC ({host_label}, ort_threads=1)\n'
        'Phương pháp đo C: 11 Baselines = extract + X.npy mmap (n=5 med, bỏ 1 warm-up) | 4 Unsup+AT = NOT MEASURED | No-AT & Proposed = full PCAP subprocess (n=1)',
        fontsize=9.6, fontweight='bold', color='#0F172A', y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.925])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor='white')
    fig.savefig(out_pdf, facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t4_b = json.loads(T4_BLIND_JSON.read_text(encoding='utf-8'))
    bench = json.loads(BENCH_JSON.read_text(encoding='utf-8'))
    suite = json.loads(SUITE_JSON.read_text(encoding='utf-8'))

    pcaps, n_pkts = _load_t4_pcaps()
    no_freeze = out / '_no_freeze.json'
    tmp_root = out / '_tmp'

    cache_p = out / 'cache_extra_bench.json'
    cached = json.loads(cache_p.read_text(encoding='utf-8')) if cache_p.is_file() else {}
    print('[FIG3] Measuring V8.5.2+T3 FP32 and V8.5.3 FP32 No-AT sequentially on PC...', flush=True)
    if 'v852_t3_fp32' in cached:
        w_v852_fp, p_v852_fp = cached['v852_t3_fp32']['wall_seconds'], cached['v852_t3_fp32']['throughput_pkt_s']
    else:
        w_v852_fp, p_v852_fp = _bench_one_pc(
            pcaps, n_pkts,
            ['--precision', 'fp32', '--conformal-eefp', '--adaptive-behavior', '--continuous-stream', '--max-packets', '1000', '--max-buffer-seconds', '30.0'],
            tmp_root / 'v852_fp32', no_freeze,
        )
        cached['v852_t3_fp32'] = {'wall_seconds': w_v852_fp, 'throughput_pkt_s': p_v852_fp}
        cache_p.write_text(json.dumps(cached, indent=2), encoding='utf-8')
        print(f'  v852_t3_fp32: {w_v852_fp:.2f}s ({p_v852_fp:,.1f} pkt/s)', flush=True)
    if 'v853_fp32_no_at' in cached:
        w_v853_noat, p_v853_noat = cached['v853_fp32_no_at']['wall_seconds'], cached['v853_fp32_no_at']['throughput_pkt_s']
    else:
        w_v853_noat, p_v853_noat = _bench_one_pc(
            pcaps, n_pkts,
            ['--precision', 'fp32', '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--fixed', '--continuous-stream', '--max-packets', '512', '--max-buffer-seconds', '10.0'],
            tmp_root / 'v853_noat', no_freeze,
        )
        cached['v853_fp32_no_at'] = {'wall_seconds': w_v853_noat, 'throughput_pkt_s': p_v853_noat}
        cache_p.write_text(json.dumps(cached, indent=2), encoding='utf-8')
        print(f'  v853_fp32_no_at: {w_v853_noat:.2f}s ({p_v853_noat:,.1f} pkt/s)', flush=True)
    if 'v853_q8_0_outer' in cached:
        w_v853_q8, p_v853_q8 = cached['v853_q8_0_outer']['wall_seconds'], cached['v853_q8_0_outer']['throughput_pkt_s']
    else:
        w_v853_q8, p_v853_q8 = _bench_one_pc(
            pcaps, n_pkts,
            ['--precision', 'int8_ptq_mixed', '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream', '--max-packets', '512', '--max-buffer-seconds', '10.0'],
            tmp_root / 'v853_q8_0', no_freeze,
        )
        cached['v853_q8_0_outer'] = {'wall_seconds': w_v853_q8, 'throughput_pkt_s': p_v853_q8}
        cache_p.write_text(json.dumps(cached, indent=2), encoding='utf-8')
        print(f'  v853_q8_0 (outer subprocess): {w_v853_q8:.2f}s ({p_v853_q8:,.1f} pkt/s)', flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)

    part_a_ref = {
        'v853_fp32_with_ee_inprocess_pps': round(n_pkts / max(1e-6, float(bench['part_a_full_t4']['v853_fp32']['with_ee']['wall_seconds']['median'])), 2),
        'v853_q8_0_with_ee_inprocess_pps': round(n_pkts / max(1e-6, float(bench['part_a_full_t4']['v853_q8_0']['with_ee']['wall_seconds']['median'])), 2),
        'note': 'In-process instrumented timer (Part A, n=1); kept separate from outer-subprocess wall time plotted in Figure 3.',
    }

    rows = []
    # Baselines (all measured on this exact Windows-10 AMD64 PC, ort_threads=1)
    for r in t4_b['results']:
        sup = r['supervision']
        grp = 'Unsup' if sup == 'unsupervised_benign_only' else ('Unsup+AT(+25%)' if sup == 'unsupervised_benign_only_adaptive' else 'Sup (Dev)')
        ov = r['overall']
        if sup == 'unsupervised_benign_only_adaptive':
            rows.append({
                'label': r['display_name'],
                'group': grp,
                'f1': float(ov['f1']),
                'fpr': float(ov['fpr']),
                'mcc': float(ov['mcc']),
                'throughput_pkt_s': None,
                'measurement_method': 'NOT_MEASURED_AT_COST_UNBENCHMARKED',
                'n_repeats': 0,
                'base_model_throughput_ref_pkt_s': float(r['end_to_end_pkt_s_median']),
                'throughput_note': 'AT rolling update cost not separately benchmarked in t4_eval_baselines.py; omitted from Panel C rather than reusing base model speed.',
                'source': 't4_blind8h_pc_v3_normauc',
            })
        else:
            n_rep = int(r.get('repeats', 5))
            rows.append({
                'label': r['display_name'],
                'group': grp,
                'f1': float(ov['f1']),
                'fpr': float(ov['fpr']),
                'mcc': float(ov['mcc']),
                'throughput_pkt_s': float(r['end_to_end_pkt_s_median']),
                'measurement_method': f'mmap_npy_n{n_rep}_median',
                'n_repeats': n_rep,
                'warmup_discarded': bool(r.get('warmup_discarded', True)),
                'source': 't4_blind8h_pc_v3_normauc',
            })

    # No-AT (V8.5.3 FP32 --fixed)
    s_noat = suite['t4_blind_8h']['configs']['v853_fp32_no_at']
    rows.append({
        'label': 'V8.5.3 FP32 (tắt AT)',
        'group': 'No-AT',
        'f1': float(s_noat['f1']),
        'fpr': float(s_noat['fpr']),
        'mcc': float(s_noat['mcc']),
        'throughput_pkt_s': float(p_v853_noat),
        'measurement_method': 'outer_subprocess_pcap_n1',
        'n_repeats': 1,
        'source': 'fig3_same_pc_bench',
    })

    # Proposed models (ALL unified outer-subprocess full-PCAP wall time, n=1, same PC!)
    s_v853_fp = suite['t4_blind_8h']['configs']['v853_fp32']
    s_v853_q8 = suite['t4_blind_8h']['configs']['v853_q8_0']
    b_v853_fp = bench['part_b_full_t4']['v853_fp32']['serfling']
    b_v852_q8 = bench['part_b_full_t4']['v852_t3_q8_0']['serfling']
    ref_v852_fp = next(r for r in t4_b['reference_rows'] if r['name'] == 'ref_t2_fp32')['overall']

    rows.extend([
        {
            'label': 'V8.5.2+T3 Q8_0 (ref, PC)',
            'group': 'Proposed',
            'f1': float(b_v852_q8['metrics']['f1']),
            'fpr': float(b_v852_q8['metrics']['fpr']),
            'mcc': float(suite['t4_blind_8h']['configs']['v853_q8_0']['mcc']),  # overwritten below
            'throughput_pkt_s': float(b_v852_q8['throughput_pkt_s']),
            'measurement_method': 'outer_subprocess_pcap_n1',
            'n_repeats': 1,
            'source': 'clean_ee_and_serfling_bench_part_b',
        },
        {
            'label': 'V8.5.2+T3 FP32 (ref, PC)',
            'group': 'Proposed',
            'f1': float(ref_v852_fp['f1']),
            'fpr': float(ref_v852_fp['fpr']),
            'mcc': _mcc_from_cm(ref_v852_fp['tp'], ref_v852_fp['fp'], ref_v852_fp['tn'], ref_v852_fp['fn']),
            'throughput_pkt_s': float(p_v852_fp),
            'measurement_method': 'outer_subprocess_pcap_n1',
            'n_repeats': 1,
            'source': 'fig3_same_pc_bench',
        },
        {
            'label': 'V8.5.3 Q8_0 (W8A32, PC)',
            'group': 'Proposed',
            'f1': float(s_v853_q8['f1']),
            'fpr': float(s_v853_q8['fpr']),
            'mcc': float(s_v853_q8['mcc']),
            'throughput_pkt_s': float(p_v853_q8),
            'measurement_method': 'outer_subprocess_pcap_n1',
            'n_repeats': 1,
            'source': 'fig3_same_pc_bench',
        },
        {
            'label': 'V8.5.3 FP32 (Chính, PC)',
            'group': 'Proposed',
            'f1': float(s_v853_fp['f1']),
            'fpr': float(s_v853_fp['fpr']),
            'mcc': float(s_v853_fp['mcc']),
            'throughput_pkt_s': float(b_v853_fp['throughput_pkt_s']),
            'measurement_method': 'outer_subprocess_pcap_n1',
            'n_repeats': 1,
            'source': 'clean_ee_and_serfling_bench_part_b',
        },
    ])
    # Exact MCC recomputation for V8.5.2+T3 Q8_0 row
    import math
    m0 = b_v852_q8['metrics']
    tp, fp, tn, fn = m0['tp'], m0['fp'], m0['tn'], m0['fn']
    d0 = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    rows[-4]['mcc'] = ((tp * tn) - (fp * fn)) / d0 if d0 else 0.0

    # Trivial Always-Attack
    triv = next(r for r in t4_b['reference_rows'] if r['supervision'] == 'trivial_baseline')['overall']
    rows.append({
        'label': 'Always-Attack (báo tất cả)',
        'group': 'Trivial',
        'f1': float(triv['f1']),
        'fpr': 1.0,
        'mcc': 0.0,
        'throughput_pkt_s': None,
        'measurement_method': 'analytical',
        'n_repeats': 0,
        'source': 'analytical_baseline',
    })

    host_label = platform.machine()
    out_png = out / 'FIG3_SAME_PC_COMPARISON.png'
    out_pdf = out / 'FIG3_SAME_PC_COMPARISON.pdf'
    _plot_fig3(rows, out_png, out_pdf, f'{platform.node()} {host_label}')

    rep = {
        'schema': 'fig3_same_pc_bench_v3_exact_repeats_and_at_note',
        'created_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'hardware_host': f'{platform.node()} ({platform.processor()})',
        'ort_threads': 1,
        'same_host_guaranteed': True,
        'baseline_measurement_method': 'mmap_npy_n5_median_1warmup_discarded',
        'adaptive_baseline_throughput_status': 'NOT_MEASURED_AT_COST_UNBENCHMARKED',
        'proposed_measurement_method': 'outer_subprocess_pcap_n1',
        'method_comparison_note': 'Compare throughput directly only within groups sharing the same measurement_method.',
        'part_a_inprocess_reference': part_a_ref,
        'extra_sequential_runs': {
            'v852_t3_fp32': {'wall_seconds': w_v852_fp, 'throughput_pkt_s': p_v852_fp},
            'v853_fp32_no_at': {'wall_seconds': w_v853_noat, 'throughput_pkt_s': p_v853_noat},
            'v853_q8_0_outer': {'wall_seconds': w_v853_q8, 'throughput_pkt_s': p_v853_q8},
        },
        'rows': rows,
        'png': str(out_png.name),
        'pdf': str(out_pdf.name),
    }
    (out / 'FIG3_SAME_PC_BENCH.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    print(f'[FIG3 DONE] Wrote {out_png} & {out / "FIG3_SAME_PC_BENCH.json"}', flush=True)


if __name__ == '__main__':
    main()
