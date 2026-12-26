# -*- coding: utf-8 -*-
"""Clean Sequential Micro-Benchmarks for Early Exit (Neural-Only) & Serfling vs Fixed-128.

Resolves Round 2 Review Mục 4.1 (P2.2) and Mục 4.2 (P2.3) in ~15-20 min with full rigor:
  - Part A (Neural-Only EE vs No-EE, strictly sequential 1 process, `ort_threads=1`):
      1. 1 full `t4_blind_8h` (`1,237,447` pkts) sequential pair (`with_ee` vs `no_ee`)
         with `OnnxRunner.__call__` timing (zero edits to frozen `runtime/` files) for
         BOTH `V8.5.3 FP32` and `V8.5.3 Q8_0 (W8A32)`.
      2. `n=3` sequential ABABAB repeats on the representative `200,000`-pkt mixed
         `t4_blind_8h` subset (`benign_20261218_231915.pcap` 67,853 pkts + first
         `132,147` pkts of `attack_session.pcap`) for `mean ± SD` variance bounds.
  - Part B (Strictly Sequential Serfling vs Fixed-128, 1 process at a time, `ort_threads=1`):
      1. 1 full `t4_blind_8h` (`1,237,447` pkts) back-to-back sequential pair (`Serfling`
         then `Fixed-128`) for BOTH `V8.5.2+T3 Q8_0` (re-measuring the advisor's `522.5s`
         vs `324.8s` question) and `V8.5.3 FP32`, with exact TP/FP/TN/FN & McNemar.
      2. `n=3` sequential ABABAB repeats on the `200,000`-pkt mixed subset for `mean ± SD`.
"""
import argparse
import csv
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
T2_ROOT = DATN / 'T2_mqtt_testbed'
RUN_V8 = EDGE_ROOT / 'run_v8_edge.py'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'clean_ee_and_serfling_bench'

_NEURAL_PROBE_SCRIPT = r"""
import json, runpy, sys, time
from pathlib import Path
from collections import defaultdict

out_probe = Path(sys.argv[1])
run_script = sys.argv[2]
sys.argv = sys.argv[2:]

edge_root = str(Path(run_script).resolve().parent)
if edge_root not in sys.path:
    sys.path.insert(0, edge_root)

import runtime.core.onnx_backend as ob
orig_call = ob.OnnxRunner.__call__
timers = defaultdict(float)
calls = defaultdict(int)
rows = defaultdict(int)

def timed_call(self, x):
    t0 = time.perf_counter()
    res = orig_call(self, x)
    dt = time.perf_counter() - t0
    timers[self.model_name] += dt
    calls[self.model_name] += 1
    rows[self.model_name] += int(len(x))
    return res

ob.OnnxRunner.__call__ = timed_call
t_all = time.perf_counter()
runpy.run_path(run_script, run_name='__main__')
wall = time.perf_counter() - t_all
out_probe.write_text(json.dumps({
    'wall_seconds': wall,
    'neural_only_seconds': sum(timers.values()),
    'non_neural_seconds': max(0.0, wall - sum(timers.values())),
    'per_subnet_seconds': dict(timers),
    'per_subnet_calls': dict(calls),
    'per_subnet_rows': dict(rows),
}, indent=2), encoding='utf-8')
"""

_FIXED_RES_WRAPPER = r"""
import runpy, sys
from pathlib import Path
fixed_n = int(sys.argv[1])
script = sys.argv[2]
sys.argv = sys.argv[2:]
edge_root = str(Path(script).resolve().parent)
if edge_root not in sys.path:
    sys.path.insert(0, edge_root)
import runtime.early_exit.conformal_eefp as ce
ce.statistical_reserved_count = lambda window_size, eta=0.10, delta=0.05: min(int(window_size), fixed_n)
runpy.run_path(script, run_name='__main__')
"""


def _load_t4_pcaps_and_labels():
    lock_dir = T2_ROOT / 't4_blind_8h_eval_rpi4'
    unpacked = EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked'
    lock = json.loads((lock_dir / 'LOCK.json').read_text(encoding='utf-8'))
    pcaps = [
        (unpacked / 'pcaps' / 'benign' / ent['name']) if ent.get('role') == 'benign' else (unpacked / 'pcaps' / ent['name'])
        for ent in lock['inputs_pcaps']
    ]
    y_true = np.fromfile(unpacked / 'locked' / 'packet_labels.u8', dtype=np.uint8)
    ben0 = unpacked / 'pcaps' / 'benign' / 'benign_20261218_231915.pcap'
    atk_p = unpacked / 'pcaps' / 'attack_session.pcap'
    return pcaps, y_true, [ben0, atk_p]


def _read_counts(pred_csv: Path, y_true: np.ndarray):
    n = len(y_true)
    preds = np.empty(n, dtype=np.uint8)
    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        ip = hdr.index('operational_attack')
        idx = 0
        for row in rdr:
            preds[idx] = 1 if int(row[ip]) == 1 else 0
            idx += 1
    assert idx == n
    valid = y_true != 255
    yt, yp = y_true[valid], preds[valid]
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'f1': float(f1), 'fpr': float(fpr)}, preds


def _stats(vals: list) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        'runs': [round(float(x), 4) for x in vals],
        'median': round(float(np.median(a)), 4),
        'mean': round(float(np.mean(a)), 4),
        'sd': round(float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, 4),
    }


def _mcnemar(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict:
    valid = y_true != 255
    ca = (p_a[valid] == y_true[valid])
    cb = (p_b[valid] == y_true[valid])
    n01 = int(np.sum((~ca) & cb))
    n10 = int(np.sum(ca & (~cb)))
    disc = n01 + n10
    if disc == 0:
        return {'n01': 0, 'n10': 0, 'chi2_cc': 0.0, 'p_exact': 1.0}
    chi2 = ((abs(n01 - n10) - 1.0) ** 2) / float(disc)
    from scipy.stats import binomtest
    pv = float(binomtest(min(n01, n10), n=disc, p=0.5, alternative='two-sided').pvalue) if disc <= 50000 else float(math.erfc(abs(n01 - n10) / math.sqrt(disc) / math.sqrt(2.0)))
    return {'n01': n01, 'n10': n10, 'chi2_cc': round(chi2, 4), 'p_exact': pv}


def _run_neural_probe(pcaps: list, flags: list, tmp_dir: Path, no_freeze: Path, limit_per_file: int = 0) -> dict:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    probe_json = tmp_dir.parent / f'_probe_{tmp_dir.name}.json'
    cmd = [
        sys.executable, '-c', _NEURAL_PROBE_SCRIPT, str(probe_json), str(RUN_V8),
        '--pcap', *[str(p) for p in pcaps],
        '--ort-threads', '1', '--freeze-marker', str(no_freeze),
        '--out', str(tmp_dir), *flags,
    ]
    if limit_per_file > 0:
        cmd.extend(['--limit-per-file', str(limit_per_file)])
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    probe = json.loads(probe_json.read_text(encoding='utf-8'))
    summ = json.loads((tmp_dir / 'summary.json').read_text(encoding='utf-8'))
    probe['decoder_forward_rows_total'] = int(summ.get('decoder_forward_rows_total', 0))
    probe['v8_exit1_packets'] = int(summ.get('v8_exit1_packets', 0))
    probe['v8_exit2_packets'] = int(summ.get('v8_exit2_packets', 0))
    probe['v8_exit3_packets'] = int(summ.get('v8_exit3_packets', 0))
    probe['packets_emitted'] = int(summ.get('packets_emitted', 0))
    probe_json.unlink(missing_ok=True)
    return probe


def _run_serfling_once(pcaps: list, flags: list, tmp_dir: Path, no_freeze: Path, fixed_n: int = None, limit_per_file: int = 0) -> tuple:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    cmd = [sys.executable, '-c', _FIXED_RES_WRAPPER, str(fixed_n), str(RUN_V8)] if fixed_n is not None else [sys.executable, str(RUN_V8)]
    cmd.extend([
        '--pcap', *[str(p) for p in pcaps],
        '--ort-threads', '1', '--freeze-marker', str(no_freeze),
        '--out', str(tmp_dir), *flags,
    ])
    if limit_per_file > 0:
        cmd.extend(['--limit-per-file', str(limit_per_file)])
    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    summ = json.loads((tmp_dir / 'summary.json').read_text(encoding='utf-8'))
    return wall, summ


def _summarize_probe_runs(runs: list) -> dict:
    w_s = _stats([r['wall_seconds'] for r in runs])
    n_s = _stats([r['neural_only_seconds'] for r in runs])
    nn_s = _stats([r['non_neural_seconds'] for r in runs])
    subnets = sorted({k for r in runs for k in r['per_subnet_seconds']})
    return {
        'packets_emitted': int(runs[0]['packets_emitted']),
        'wall_seconds': w_s,
        'neural_only_seconds': n_s,
        'non_neural_seconds': nn_s,
        'neural_share_median': float(n_s['median'] / max(1e-6, w_s['median'])),
        'decoder_forward_rows_total': int(runs[0]['decoder_forward_rows_total']),
        'v8_exit1_packets': int(runs[0]['v8_exit1_packets']),
        'v8_exit2_packets': int(runs[0]['v8_exit2_packets']),
        'v8_exit3_packets': int(runs[0]['v8_exit3_packets']),
        'per_subnet_seconds_median': {sk: round(float(np.median([r['per_subnet_seconds'].get(sk, 0.0) for r in runs])), 4) for sk in subnets},
        'per_subnet_rows': {sk: int(runs[0]['per_subnet_rows'].get(sk, 0)) for sk in subnets},
    }


def _savings(we: dict, ne: dict) -> dict:
    ns_saved = ne['neural_only_seconds']['median'] - we['neural_only_seconds']['median']
    dr_saved = ne['decoder_forward_rows_total'] - we['decoder_forward_rows_total']
    ws_saved = ne['wall_seconds']['median'] - we['wall_seconds']['median']
    return {
        'neural_only_saved_seconds': round(ns_saved, 4),
        'neural_only_saved_pct': round(100.0 * ns_saved / max(1e-6, ne['neural_only_seconds']['median']), 2),
        'decoder_rows_saved': int(dr_saved),
        'decoder_rows_saved_pct': round(100.0 * dr_saved / max(1, ne['decoder_forward_rows_total']), 2),
        'pipeline_saved_seconds': round(ws_saved, 4),
        'pipeline_saved_pct': round(100.0 * ws_saved / max(1e-6, ne['wall_seconds']['median']), 2),
    }


def _render_md(rep: dict) -> str:
    lines = [
        '# Clean Sequential Benchmarks: Neural-Only Early Exit & Serfling vs Fixed-128',
        '',
        f"- **Created (UTC):** `{rep['created_at_utc']}`",
        f"- **Hardware Host:** `{rep['hardware_host']}` | **ORT Threads:** `1` | **Mode:** strictly sequential (1 process at a time)",
        '',
        '## Part A — Full `t4_blind_8h` (`1,237,447` pkts) Neural-Only EE vs No-EE (`n=1` full sequential pair)',
        '',
        '| Variant | Mode | Neural-Only (s) | Pipeline (s) | Throughput (pkt/s) | Neural Share | Decoder Rows |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for vk, info in rep['part_a_full_t4'].items():
        for mk in ('with_ee', 'no_ee'):
            m = info[mk]
            pps = m['packets_emitted'] / max(1e-6, m['wall_seconds']['median'])
            lines.append(
                f"| `{vk}` | `{mk}` | {m['neural_only_seconds']['median']:.3f} | {m['wall_seconds']['median']:.2f} "
                f"| {pps:,.1f} | {m['neural_share_median']*100:.2f}% | {m['decoder_forward_rows_total']:,} |"
            )
        sv = info['savings_with_ee_vs_no_ee']
        lines.append(
            f"> **`{vk}` full `t4_blind_8h` savings:** neural-only **`{sv['neural_only_saved_pct']:.2f}%`** (`{sv['neural_only_saved_seconds']:.3f}s`), "
            f"decoder rows **`{sv['decoder_rows_saved_pct']:.2f}%`** (`{sv['decoder_rows_saved']:,}`), full pipeline **`{sv['pipeline_saved_pct']:.2f}%`**."
        )
    lines += [
        '',
        '## Part A (Repeated) — `200,000`-pkt Mixed Subset (`n=3` ABABAB sequential)',
        '',
        '| Variant | Mode | Neural-Only Mean ± SD (s) | Pipeline Mean ± SD (s) | Neural Saved | Decoder Saved | Pipeline Saved |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for vk, info in rep['part_a_subset_3x'].items():
        sv = info['savings_with_ee_vs_no_ee']
        for mk in ('with_ee', 'no_ee'):
            m = info[mk]
            lines.append(
                f"| `{vk}` | `{mk}` | {m['neural_only_seconds']['mean']:.3f} ± {m['neural_only_seconds']['sd']:.3f} "
                f"| {m['wall_seconds']['mean']:.2f} ± {m['wall_seconds']['sd']:.2f} "
                f"| {sv['neural_only_saved_pct']:.2f}% | {sv['decoder_rows_saved_pct']:.2f}% | {sv['pipeline_saved_pct']:.2f}% |"
            )
    lines += [
        '',
        '## Part B — Full `t4_blind_8h` Strictly Sequential Serfling vs Fixed-128 (`n=1` pair + `n=3` subset)',
        '',
        '| Variant | Scope | Serfling (s) | Fixed-128 (s) | Δs | Δ% | FP (Serf / Fix) | F1 (Serf / Fix) |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for vk in ('v852_t3_q8_0', 'v853_fp32'):
        fb = rep['part_b_full_t4'][vk]
        lines.append(
            f"| `{vk}` | full 1.24M | {fb['serfling']['wall_seconds']['median']:.2f} | {fb['fixed_128']['wall_seconds']['median']:.2f} "
            f"| {fb['delta_seconds_median']:+.2f}s | {fb['delta_pct_median']:+.2f}% "
            f"| {fb['serfling']['metrics']['fp']:,} / {fb['fixed_128']['metrics']['fp']:,} "
            f"| {fb['serfling']['metrics']['f1']*100:.3f}% / {fb['fixed_128']['metrics']['f1']*100:.3f}% |"
        )
        sb = rep['part_b_subset_3x'][vk]
        lines.append(
            f"| `{vk}` | 200k ×3 ABABAB | {sb['serfling']['wall_seconds']['mean']:.2f} ± {sb['serfling']['wall_seconds']['sd']:.2f} "
            f"| {sb['fixed_128']['wall_seconds']['mean']:.2f} ± {sb['fixed_128']['wall_seconds']['sd']:.2f} "
            f"| {sb['delta_seconds_median']:+.2f}s | {sb['delta_pct_median']:+.2f}% | — | — |"
        )
    lines.append('')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tmp_root = out / '_tmp'
    tmp_root.mkdir(parents=True, exist_ok=True)
    no_freeze = out / '_no_freeze_marker.json'
    pcaps_full, y_true, pcaps_sub = _load_t4_pcaps_and_labels()
    sub_limit = 132147  # 67,853 benign + 132,147 attack = 200,000 total packets

    t0 = time.perf_counter()
    V853_COMMON = ['--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream', '--max-packets', '512', '--max-buffer-seconds', '10.0']
    V852_COMMON = ['--conformal-eefp', '--adaptive-behavior', '--continuous-stream', '--max-packets', '1000', '--max-buffer-seconds', '30.0']

    # Part A1: Full t4_blind_8h sequential pair
    print('[PART A1] Full t4_blind_8h Neural-Only EE vs No-EE (sequential)...', flush=True)
    part_a_full = {}
    for vk, prec in [('v853_fp32', 'fp32'), ('v853_q8_0', 'int8_ptq_mixed')]:
        we = _summarize_probe_runs([_run_neural_probe(pcaps_full, ['--precision', prec, *V853_COMMON], tmp_root / f'af_{vk}_ee', no_freeze)])
        ne = _summarize_probe_runs([_run_neural_probe(pcaps_full, ['--precision', prec, *V853_COMMON, '--disable-early-exit'], tmp_root / f'af_{vk}_noee', no_freeze)])
        sv = _savings(we, ne)
        part_a_full[vk] = {'with_ee': we, 'no_ee': ne, 'savings_with_ee_vs_no_ee': sv}
        print(f'  [A1] {vk}: neural={we["neural_only_seconds"]["median"]:.3f}s vs {ne["neural_only_seconds"]["median"]:.3f}s ({sv["neural_only_saved_pct"]:.2f}%) | dec={we["decoder_forward_rows_total"]:,} vs {ne["decoder_forward_rows_total"]:,} ({sv["decoder_rows_saved_pct"]:.2f}%) | wall={we["wall_seconds"]["median"]:.1f}s vs {ne["wall_seconds"]["median"]:.1f}s ({sv["pipeline_saved_pct"]:.2f}%)', flush=True)

    # Part A2: 200k subset n=3 ABABAB sequential
    print(f'[PART A2] 200k mixed subset Neural-Only EE vs No-EE (n={args.repeats} ABABAB)...', flush=True)
    part_a_sub = {}
    for vk, prec in [('v853_fp32', 'fp32'), ('v853_q8_0', 'int8_ptq_mixed')]:
        bkt = {'with_ee': [], 'no_ee': []}
        for ri in range(args.repeats):
            for mode, extra in [('with_ee', []), ('no_ee', ['--disable-early-exit'])]:
                pr = _run_neural_probe(pcaps_sub, ['--precision', prec, *V853_COMMON, *extra], tmp_root / f'as_{vk}_{mode}_{ri}', no_freeze, limit_per_file=sub_limit)
                bkt[mode].append(pr)
        we = _summarize_probe_runs(bkt['with_ee'])
        ne = _summarize_probe_runs(bkt['no_ee'])
        sv = _savings(we, ne)
        part_a_sub[vk] = {'with_ee': we, 'no_ee': ne, 'savings_with_ee_vs_no_ee': sv}
        print(f'  [A2] {vk}: neural_saved={sv["neural_only_saved_pct"]:.2f}% dec_saved={sv["decoder_rows_saved_pct"]:.2f}% pipe_saved={sv["pipeline_saved_pct"]:.2f}%', flush=True)

    # Part B1: Full t4_blind_8h strictly sequential Serfling vs Fixed-128
    print('[PART B1] Full t4_blind_8h strictly sequential Serfling vs Fixed-128...', flush=True)
    part_b_full = {}
    for vk, base_flags in [
        ('v852_t3_q8_0', ['--precision', 'int8_ptq_mixed', *V852_COMMON]),
        ('v853_fp32', ['--precision', 'fp32', *V853_COMMON]),
    ]:
        ds = tmp_root / f'bf_{vk}_serf'
        df = tmp_root / f'bf_{vk}_fix'
        ws_val, ss = _run_serfling_once(pcaps_full, base_flags, ds, no_freeze, fixed_n=None)
        wf_val, sf = _run_serfling_once(pcaps_full, base_flags, df, no_freeze, fixed_n=128)
        ms, ps = _read_counts(ds / 'predictions.csv', y_true)
        mf, pf = _read_counts(df / 'predictions.csv', y_true)
        delta_s = ws_val - wf_val
        part_b_full[vk] = {
            'serfling': {'wall_seconds': _stats([ws_val]), 'throughput_pkt_s': round(len(y_true) / max(1e-6, ws_val), 2), 'metrics': ms, 'decoder_forward_rows_total': int(ss.get('decoder_forward_rows_total', 0))},
            'fixed_128': {'wall_seconds': _stats([wf_val]), 'throughput_pkt_s': round(len(y_true) / max(1e-6, wf_val), 2), 'metrics': mf, 'decoder_forward_rows_total': int(sf.get('decoder_forward_rows_total', 0))},
            'delta_seconds_median': round(delta_s, 3),
            'delta_pct_median': round(100.0 * delta_s / max(1e-6, wf_val), 2),
            'mcnemar_serfling_vs_fixed128': _mcnemar(y_true, ps, pf),
        }
        print(f'  [B1] {vk}: Serfling={ws_val:.2f}s vs Fixed128={wf_val:.2f}s (Δ={delta_s:+.2f}s, {part_b_full[vk]["delta_pct_median"]:+.2f}%) | FP={ms["fp"]:,} vs {mf["fp"]:,}', flush=True)

    # Part B2: 200k subset n=3 ABABAB sequential Serfling vs Fixed-128
    print(f'[PART B2] 200k mixed subset Serfling vs Fixed-128 (n={args.repeats} ABABAB)...', flush=True)
    part_b_sub = {}
    for vk, base_flags in [
        ('v852_t3_q8_0', ['--precision', 'int8_ptq_mixed', *V852_COMMON]),
        ('v853_fp32', ['--precision', 'fp32', *V853_COMMON]),
    ]:
        ws_list, wf_list = [], []
        for ri in range(args.repeats):
            ws_v, _ = _run_serfling_once(pcaps_sub, base_flags, tmp_root / f'bs_{vk}_s_{ri}', no_freeze, fixed_n=None, limit_per_file=sub_limit)
            wf_v, _ = _run_serfling_once(pcaps_sub, base_flags, tmp_root / f'bs_{vk}_f_{ri}', no_freeze, fixed_n=128, limit_per_file=sub_limit)
            ws_list.append(ws_v)
            wf_list.append(wf_v)
        ws, wf = _stats(ws_list), _stats(wf_list)
        delta_s = ws['median'] - wf['median']
        part_b_sub[vk] = {
            'serfling': {'wall_seconds': ws},
            'fixed_128': {'wall_seconds': wf},
            'delta_seconds_median': round(delta_s, 3),
            'delta_pct_median': round(100.0 * delta_s / max(1e-6, wf['median']), 2),
        }
        print(f'  [B2] {vk}: Serfling={ws["mean"]:.2f}±{ws["sd"]:.2f}s vs Fixed128={wf["mean"]:.2f}±{wf["sd"]:.2f}s ({part_b_sub[vk]["delta_pct_median"]:+.2f}%)', flush=True)

    shutil.rmtree(tmp_root, ignore_errors=True)

    report = {
        'schema': 'clean_ee_serfling_bench_v2',
        'created_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'total_wall_seconds': round(time.perf_counter() - t0, 2),
        'hardware_host': f'{platform.node()} ({platform.processor()})',
        'ort_threads': 1,
        'sequential_single_process': True,
        'subset_packets_target': 200000,
        'repeats': int(args.repeats),
        'dataset': 't4_blind_8h (1,237,447 packets full + 200,000 packets mixed subset)',
        'part_a_full_t4': part_a_full,
        'part_a_subset_3x': part_a_sub,
        'part_b_full_t4': part_b_full,
        'part_b_subset_3x': part_b_sub,
        'cross_references': {
            'v852_t3_decoder_rows_no_ee_review_fixes': 78995,
            'v852_t3_decoder_rows_with_ee_review_fixes': 62437,
            'v852_t3_decoder_rows_saved_pct': 20.96,
            'pi4_t3_blind_full_pipeline_saved_pct': 2.52,
            'pi4_pyspy_neural_share_pct': 14.84,
            'prior_parallel_serfling_seconds': 522.54,
            'prior_parallel_fixed128_seconds': 324.83,
            'prior_parallel_workers': 4,
        },
    }
    (out / 'CLEAN_EE_SERFLING_BENCH.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out / 'CLEAN_EE_SERFLING_BENCH.md').write_text(_render_md(report), encoding='utf-8')
    print(f'[BENCH DONE] Wrote {out / "CLEAN_EE_SERFLING_BENCH.json"} ({report["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
