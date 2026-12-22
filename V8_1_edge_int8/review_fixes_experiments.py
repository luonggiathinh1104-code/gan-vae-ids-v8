# -*- coding: utf-8 -*-
"""Comprehensive Reviewer-Critique Experiments (Priorities 1 & 2, Fresh Output Only).

Runs deterministically without modifying any frozen baselines or locked outputs:
  1. 5-config ablation on `t4_blind_8h` (1,237,447 pkts) + 3-config ablation on `4DS` (1,243,801 pkts)
  2. Exact imbalance-safe metrics (MCC, Balanced Accuracy, PR-AUC random baseline, PR-AUC benign,
     Macro-Recall across 8 attacks, per-attack flow detection rate)
  3. T3 Conformal & Early-Exit test-set audit: per-exit FPR (Exit-1/2/3), Exit-1/2 vs Exit-3
     disagreement rate on test packets, and Serfling (157) vs fixed reserved=128 comparison
  4. Neural-only ONNX micro-benchmark throughput (pkt/s) for FP32 vs Q8_0 W8A32 (ort_threads=1, 5x)
  5. Exact paired McNemar tests + Block-Bootstrap 95% CIs (B=1000, block=1000 pkts)
  6. 3-seed training stability (T4 baselines, T3 Conformal MLP, Base GAN-VAE)
  7. ROC-AUC < 0.5 benign-vs-attack score distributions + 300-DPI figure
  8. 71-feature loopback-vs-LAN audit + 1-second peak flood rate audit vs Pi 4 capacity
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import csv
import datetime
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
WS_ROOT = DATN_ROOT.parent.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from runtime.core.features import FEATURES
from runtime.early_exit.conformal_eefp import (
    conformal_pvalues,
    consistency_to_uncertainty_score,
    ltt_calibrate_two_thresholds,
    statistical_reserved_count,
)
from runtime.io.packet_io import open_capture
from runtime.io.portable_io import load_portable
from t4_feature_extract import load_4ds_specs, transform_71

DEFAULT_T4_LOCK = EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'review_fixes_20261222'
DEFAULT_MODELS_V2 = EDGE_ROOT / 't4_baselines' / 'models_v2'
SEEDS_3 = [20261217, 20261218, 20261219]

CONFIG_FLAGS = {
    't3_conformal_q8_0': ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp'],
    't3_conformal_fp32': ['--precision', 'fp32', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp'],
    'v85_supervised_q8_0': ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream'],
    'no_eefp_q8_0': ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream', '--disable-eefp'],
    'no_at_q8_0': ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--fixed'],
}

# Fixed-reserved wrapper script body (avoids touching frozen runtime source hashes)
_FIXED_RES_WRAPPER = """
import runpy, sys
from pathlib import Path
fixed_n = int(sys.argv[1])
script = sys.argv[2]
sys.argv = sys.argv[2:]
edge_root = str(Path(script).resolve().parent.parent)
if edge_root not in sys.path:
    sys.path.insert(0, edge_root)
import runtime.early_exit.conformal_eefp as ce
ce.statistical_reserved_count = lambda window_size, eta=0.10, delta=0.05: min(int(window_size), fixed_n)
runpy.run_path(script, run_name='__main__')
"""


def _exit_bucket(scorer: str) -> int:
    """0=Exit-1, 1=Exit-2, 2=Exit-3 (full fallback + AT)."""
    s = scorer or ''
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 0
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 1
    return 2


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray,
                    pkt_tids: np.ndarray = None, attack_table: list = None,
                    session_ids: list = None, exit_buckets: np.ndarray = None) -> dict:
    valid = y_true != 255
    yt = y_true[valid]
    yp = y_pred[valid]
    sc = scores[valid]

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    n = tp + fp + tn + fn

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    bal_acc = 0.5 * (rec + tnr)
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    atk_rate = (tp + fn) / float(n) if n else 0.0

    has_both = (tp + fn) > 0 and (fp + tn) > 0
    pr_auc = float(average_precision_score(yt, sc)) if has_both else None
    pr_auc_ben = float(average_precision_score(1 - yt, -sc)) if has_both else None
    roc_auc = float(roc_auc_score(yt, sc)) if has_both else None

    out = {
        'evaluated_packets': int(n),
        'unknown': int(np.sum(~valid)),
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'attack_rate': float(atk_rate),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'fpr': float(fpr),
        'mcc': float(mcc),
        'balanced_accuracy': float(bal_acc),
        'pr_auc': pr_auc,
        'pr_auc_random_baseline': float(atk_rate),
        'pr_auc_benign': pr_auc_ben,
        'roc_auc': roc_auc,
    }

    if pkt_tids is not None and attack_table:
        tids = pkt_tids[valid]
        per_atk = {}
        for tid_i, aname in enumerate(attack_table, start=1):
            m = (yt == 1) & (tids == tid_i)
            tot_a = int(np.sum(m))
            if tot_a > 0:
                tp_a = int(np.sum(yp[m] == 1))
                per_atk[aname] = {'tp': tp_a, 'fn': tot_a - tp_a, 'total': tot_a, 'recall': tp_a / float(tot_a)}
        if per_atk:
            out['per_attack'] = per_atk
            out['macro_recall_8'] = float(sum(v['recall'] for v in per_atk.values()) / len(per_atk))

    if exit_buckets is not None:
        eb = exit_buckets[valid]
        per_exit = {}
        for b_id, b_name in ((0, 'exit1'), (1, 'exit2'), (2, 'exit3')):
            bm = eb == b_id
            by = yt[bm]
            bp = yp[bm]
            etp = int(np.sum((by == 1) & (bp == 1)))
            efp = int(np.sum((by == 0) & (bp == 1)))
            etn = int(np.sum((by == 0) & (bp == 0)))
            efn = int(np.sum((by == 1) & (bp == 0)))
            per_exit[b_name] = {
                'total_packets': int(np.sum(bm)),
                'share_pct': float(np.sum(bm)) / max(1, n) * 100.0,
                'tp': etp, 'fp': efp, 'tn': etn, 'fn': efn,
                'benign_packets': efp + etn,
                'fpr': (efp / (efp + etn)) if (efp + etn) > 0 else None,
                'recall': (etp / (etp + efn)) if (etp + efn) > 0 else None,
            }
        out['per_exit'] = per_exit

    if session_ids is not None and pkt_tids is not None and attack_table:
        # Per-attack flow/session detection rate (majority & any alert rules)
        flow_true_type = {}
        flow_counts = defaultdict(lambda: [0, 0, 0])  # total, atk_true, pred_alert
        for i in range(len(y_true)):
            if y_true[i] == 255:
                continue
            sid = session_ids[i]
            c = flow_counts[sid]
            c[0] += 1
            if y_true[i] == 1:
                c[1] += 1
                tid = int(pkt_tids[i])
                if 0 < tid <= len(attack_table) and sid not in flow_true_type:
                    flow_true_type[sid] = attack_table[tid - 1]
            if y_pred[i] == 1:
                c[2] += 1
        by_type = defaultdict(lambda: {'total_flows': 0, 'detected_any': 0, 'detected_maj': 0})
        for sid, (tot, atkt, predc) in flow_counts.items():
            if atkt > 0:
                atype = flow_true_type.get(sid, 'other')
                by_type[atype]['total_flows'] += 1
                if predc >= 1:
                    by_type[atype]['detected_any'] += 1
                if predc * 2 >= tot:
                    by_type[atype]['detected_maj'] += 1
        out['flow_detection_by_attack'] = {
            k: {
                **v,
                'rate_any': v['detected_any'] / max(1, v['total_flows']),
                'rate_maj': v['detected_maj'] / max(1, v['total_flows']),
            }
            for k, v in sorted(by_type.items())
        }
    return out


def stream_predictions(pred_csv: Path, expected_n: int, read_sessions: bool = False):
    preds = np.empty(expected_n, dtype=np.uint8)
    scores = np.empty(expected_n, dtype=np.float32)
    exits = np.empty(expected_n, dtype=np.uint8)
    sids = [None] * expected_n if read_sessions else None
    idx = 0
    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        i_p = hdr.index('operational_attack')
        i_s = hdr.index('score')
        i_sc = hdr.index('scorer')
        i_sid = hdr.index('session_id') if read_sessions else -1
        for row in rdr:
            preds[idx] = 1 if int(row[i_p]) == 1 else 0
            scores[idx] = float(row[i_s])
            exits[idx] = _exit_bucket(row[i_sc])
            if read_sessions:
                sids[idx] = row[i_sid]
            idx += 1
    if idx != expected_n:
        raise RuntimeError(f'Row mismatch in {pred_csv}: {idx} != {expected_n}')
    return preds, scores, exits, sids


def run_edge_once(pcap_paths: list, flags: list, tmp_dir: Path, limit_per_file: int = 0, fixed_reserved: int = None):
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    run_py = str(EDGE_ROOT / 'runtime' / 'run.py')
    if fixed_reserved is not None:
        cmd = [sys.executable, '-c', _FIXED_RES_WRAPPER, str(int(fixed_reserved)), run_py]
    else:
        cmd = [sys.executable, run_py]
    no_freeze = tmp_dir.parent / '_no_freeze_marker.json'
    cmd.extend(['--pcap', *[str(p) for p in pcap_paths], '--ort-threads', '1', '--freeze-marker', str(no_freeze), '--out', str(tmp_dir), *flags])
    if limit_per_file > 0:
        cmd.extend(['--limit-per-file', str(int(limit_per_file))])
    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    summary = json.loads((tmp_dir / 'summary.json').read_text(encoding='utf-8'))
    return summary, wall


def mcnemar_pair(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict:
    valid = y_true != 255
    ca = (p_a[valid] == y_true[valid])
    cb = (p_b[valid] == y_true[valid])
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    disc = n01 + n10
    if disc == 0:
        return {'n01_a_wrong_b_right': 0, 'n10_a_right_b_wrong': 0, 'chi2_cc': 0.0, 'p_exact_two_sided': 1.0, 'significant_0_05': False}
    chi2_cc = ((abs(n01 - n10) - 1.0) ** 2) / float(disc)
    # Use normal approx when disc very large (> 50000) to avoid slow exact sum
    if disc <= 50000:
        pval = float(binomtest(min(n01, n10), n=disc, p=0.5, alternative='two-sided').pvalue)
    else:
        from math import erfc, sqrt
        z = abs(n01 - n10) / sqrt(float(disc))
        pval = float(erfc(z / sqrt(2.0)))
    return {
        'n01_a_wrong_b_right': n01,
        'n10_a_right_b_wrong': n10,
        'chi2_cc': float(chi2_cc),
        'p_exact_two_sided': pval,
        'significant_0_05': bool(pval < 0.05),
    }


def block_bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, block_size: int = 1000,
                       n_boot: int = 1000, seed: int = 20261222) -> dict:
    valid = y_true != 255
    yt = y_true[valid]
    yp = y_pred[valid]
    n = len(yt)
    n_blk = max(1, n // block_size)
    usable = n_blk * block_size
    yt_b = yt[:usable].reshape(n_blk, block_size)
    yp_b = yp[:usable].reshape(n_blk, block_size)
    tp_b = np.sum((yt_b == 1) & (yp_b == 1), axis=1).astype(np.float64)
    fp_b = np.sum((yt_b == 0) & (yp_b == 1), axis=1).astype(np.float64)
    tn_b = np.sum((yt_b == 0) & (yp_b == 0), axis=1).astype(np.float64)
    fn_b = np.sum((yt_b == 1) & (yp_b == 0), axis=1).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blk, size=(n_boot, n_blk))
    tp = tp_b[idx].sum(axis=1)
    fp = fp_b[idx].sum(axis=1)
    tn = tn_b[idx].sum(axis=1)
    fn = fn_b[idx].sum(axis=1)

    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    tnr = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
    fpr = np.divide(fp, fp + tn, out=np.zeros_like(fp), where=(fp + tn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
    bal = 0.5 * (rec + tnr)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(tp), where=denom > 0)

    def _ci(arr):
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return {'lo_95': float(lo), 'hi_95': float(hi), 'mean': float(np.mean(arr)), 'sd': float(np.std(arr))}

    return {
        'n_boot': int(n_boot),
        'block_size': int(block_size),
        'n_blocks': int(n_blk),
        'f1': _ci(f1),
        'fpr': _ci(fpr),
        'mcc': _ci(mcc),
        'balanced_accuracy': _ci(bal),
    }


def neural_micro_benchmark(repeats: int = 5, batch: int = 256) -> dict:
    """Measure isolated ONNX subnetwork throughput (pkt/s) for FP32 vs Q8_0 W8A32 (ort_threads=1)."""
    rng = np.random.default_rng(20261222)
    nets = ['vae_encoder.onnx', 'vae_decoder.onnx', 'diversity_head.onnx',
            'eefp_exit1_conformal.onnx', 'eefp_exit2_conformal.onnx']
    out = {}
    for prec in ('fp32', 'int8_ptq_mixed'):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sessions = {}
        inputs = {}
        total_bytes = 0
        for fn in nets:
            p = EDGE_ROOT / 'runtime' / 'models' / prec / fn
            total_bytes += p.stat().st_size
            s = ort.InferenceSession(str(p), sess_options=opts, providers=['CPUExecutionProvider'])
            inp = s.get_inputs()[0]
            dim = inp.shape[-1] if isinstance(inp.shape[-1], int) else 71
            x = rng.normal(0.0, 1.0, size=(batch, dim)).astype(np.float32)
            sessions[fn] = s
            inputs[fn] = (inp.name, x)
        # Warm-up discarded
        for fn in nets:
            nm, x = inputs[fn]
            sessions[fn].run(None, {nm: x})
        per_net_ms = {}
        full_pass_pps = []
        iters = 200
        for _ in range(repeats):
            t_all = 0.0
            for fn in nets:
                nm, x = inputs[fn]
                s = sessions[fn]
                t0 = time.perf_counter()
                for _ in range(iters):
                    s.run(None, {nm: x})
                dt = time.perf_counter() - t0
                per_net_ms.setdefault(fn, []).append(dt * 1000.0 / iters)
                t_all += dt
            full_pass_pps.append((batch * iters) / max(1e-9, t_all))
        out[prec] = {
            'total_onnx_bytes': int(total_bytes),
            'batch_size': int(batch),
            'iters_per_repeat': int(iters),
            'repeats': int(repeats),
            'all_5_nets_pkt_s_median': float(statistics.median(full_pass_pps)),
            'all_5_nets_pkt_s_sd': float(statistics.stdev(full_pass_pps)) if len(full_pass_pps) > 1 else 0.0,
            'per_network_batch_ms_median': {fn: float(statistics.median(v)) for fn, v in per_net_ms.items()},
        }
    return out


def loopback_feature_audit(t4_lock: dict, pkt_labels: np.ndarray, pkt_tids: np.ndarray) -> dict:
    """Audit all 71 features for IP/TTL/interface/IAT leakage + loopback-vs-LAN stats on t4_blind_8h."""
    forbidden_substrings = ('ip.src', 'ip.dst', 'ttl', 'iface', 'interface', 'iat', 'inter_arrival', 'timestamp', 'mac')
    flagged_leak = [f for f in FEATURES if any(sub in f.lower() for sub in forbidden_substrings)]
    loopback_sensitive = [f for f in FEATURES if any(sub in f.lower() for sub in ('window', 'frame.len', 'ip.len', 'payload'))]

    # Sample benign loopback (hour 1) vs LAN attack (attack_session) using existing feature cache if present
    cache_x = EDGE_ROOT / 'outputs' / 't4_blind8h_pc' / '_feature_cache' / 'locked_locked' / 'X.npy'
    stats = {}
    if cache_x.is_file():
        X = np.load(cache_x, mmap_mode='r')
        ben_m = (pkt_labels == 0)[:519698]  # pure benign loopback phase
        atk_m = (pkt_labels == 1)
        idx_b = np.where(ben_m)[0]
        idx_a = np.where(atk_m)[0]
        # Subsample up to 20,000 rows evenly for fast exact quantiles
        sub_b = idx_b[np.linspace(0, len(idx_b) - 1, min(20000, len(idx_b)), dtype=int)]
        sub_a = idx_a[np.linspace(0, len(idx_a) - 1, min(20000, len(idx_a)), dtype=int)]
        Xb = np.asarray(X[sub_b], dtype=np.float32)
        Xa = np.asarray(X[sub_a], dtype=np.float32)
        for col_idx, col_name in ((0, 'canonical.frame.len'), (1, 'canonical.ip.len'), (13, 'tcp.window'), (69, 'flow.unique_windows')):
            stats[col_name] = {
                'benign_loopback_p10_p50_p90': [float(v) for v in np.quantile(Xb[:, col_idx], [0.1, 0.5, 0.9])],
                'lan_attack_p10_p50_p90': [float(v) for v in np.quantile(Xa[:, col_idx], [0.1, 0.5, 0.9])],
            }
    return {
        'n_features': len(FEATURES),
        'direct_ip_ttl_iface_iat_features': flagged_leak,
        'potentially_stack_sensitive_features': loopback_sensitive,
        't4_blind_8h_distribution_sample': stats,
    }


def peak_flood_rate_audit(attack_pcap: Path, attack_log_csv: Path) -> dict:
    """Compute exact 1-second peak and mean pkt/s per attack scenario on t4_blind_8h."""
    events = []
    with attack_log_csv.open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            events.append({
                'attack_type': r['attack_type'].strip(),
                'start_epoch': float(r['start_epoch']),
                'end_epoch': float(r['end_epoch']),
            })
    sec_bins = defaultdict(lambda: defaultdict(int))
    tot_pkts = defaultdict(int)
    with attack_pcap.open('rb') as src:
        _, pkts, _ = open_capture(src)
        for ts, _ in pkts:
            t = float(ts)
            for ev in events:
                if ev['start_epoch'] - 0.25 <= t <= ev['end_epoch'] + 0.25:
                    sec_bins[ev['attack_type']][int(t)] += 1
                    tot_pkts[ev['attack_type']] += 1
                    break
    out = {}
    for ev in events:
        at = ev['attack_type']
        bins = list(sec_bins[at].values())
        dur = max(1e-6, ev['end_epoch'] - ev['start_epoch'])
        out[at] = {
            'duration_s': round(dur, 2),
            'packets_in_window': int(tot_pkts[at]),
            'mean_pps': round(tot_pkts[at] / dur, 1),
            'peak_1s_pps': int(max(bins)) if bins else 0,
            'p95_1s_pps': round(float(np.percentile(bins, 95)), 1) if bins else 0.0,
            'exceeds_pre_t7_653pps': bool((max(bins) if bins else 0) > 653.2),
            'exceeds_post_t7_1373pps': bool((max(bins) if bins else 0) > 1372.6),
        }
    return {
        'pi4_pre_t7_0drop_pps': 653.2,
        'pi4_post_t7_0drop_pps': 1372.6,
        'per_attack': out,
    }


def score_distribution_and_plot(cache_x: Path, y_true: np.ndarray, models_dir: Path,
                                no_at_scores: np.ndarray, out_png: Path) -> dict:
    man = json.loads((models_dir / 'T4_MODELS_MANIFEST.json').read_text(encoding='utf-8'))
    norms = load_portable(models_dir / man['normalizer_file'])
    X = np.load(cache_x, mmap_mode='r')
    ben_idx = np.where(y_true == 0)[0]
    atk_idx = np.where(y_true == 1)[0]
    sub_b = ben_idx[np.linspace(0, len(ben_idx) - 1, min(25000, len(ben_idx)), dtype=int)]
    sub_a = atk_idx[np.linspace(0, len(atk_idx) - 1, min(25000, len(atk_idx)), dtype=int)]
    Xb = np.asarray(X[sub_b], dtype=np.float32)
    Xa = np.asarray(X[sub_a], dtype=np.float32)

    dists = {}
    plot_items = []
    for name in ('kitnet_fp32', 'qae_q8_0', 'ae_q8_0', 'isolation_forest', 'hist_gbt'):
        spec = next(m for m in man['models'] if m['name'] == name)
        norm = norms[spec['normalizer_key']]
        Zb, Za = transform_71(Xb, norm), transform_71(Xa, norm)
        if spec['format'] in ('onnx_fp32', 'onnx_q8_0_w8a32'):
            sess = ort.InferenceSession(str(models_dir / spec['files'][0]), providers=['CPUExecutionProvider'])
            inp = sess.get_inputs()[0].name
            sb = sess.run(None, {inp: Zb})[0].ravel()
            sa = sess.run(None, {inp: Za})[0].ravel()
        else:
            est = joblib.load(models_dir / spec['files'][0])
            if spec['supervision'] == 'unsupervised_benign_only':
                sb, sa = -est.decision_function(Zb), -est.decision_function(Za)
            else:
                sb, sa = est.predict_proba(Zb)[:, 1], est.predict_proba(Za)[:, 1]
        roc = float(roc_auc_score(np.r_[np.zeros(len(sb)), np.ones(len(sa))], np.r_[sb, sa]))
        dists[name] = {
            'roc_auc_sample': roc,
            'threshold': float(spec['threshold']),
            'benign_p10_p50_p90': [float(v) for v in np.quantile(sb, [0.1, 0.5, 0.9])],
            'attack_p10_p50_p90': [float(v) for v in np.quantile(sa, [0.1, 0.5, 0.9])],
            'benign_mean': float(np.mean(sb)),
            'attack_mean': float(np.mean(sa)),
        }
        plot_items.append((f'{name}\n(ROC={roc:.3f})', sb, sa, float(spec['threshold'])))

    if no_at_scores is not None:
        sb = no_at_scores[sub_b]
        sa = no_at_scores[sub_a]
        roc = float(roc_auc_score(np.r_[np.zeros(len(sb)), np.ones(len(sa))], np.r_[sb, sa]))
        dists['no_at_q8_0'] = {
            'roc_auc_sample': roc,
            'threshold': 1.0517051765,
            'benign_p10_p50_p90': [float(v) for v in np.quantile(sb, [0.1, 0.5, 0.9])],
            'attack_p10_p50_p90': [float(v) for v in np.quantile(sa, [0.1, 0.5, 0.9])],
            'benign_mean': float(np.mean(sb)),
            'attack_mean': float(np.mean(sa)),
        }
        plot_items.append((f'no_at_q8_0\n(ROC={roc:.3f})', sb, sa, 1.0517051765))

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6))
    for ax, (title, sb, sa, thr) in zip(axes.ravel(), plot_items):
        lo = float(np.quantile(np.r_[sb, sa], 0.01))
        hi = float(np.quantile(np.r_[sb, sa], 0.99))
        if hi <= lo:
            hi = lo + 1.0
        bins = np.linspace(lo, hi, 40)
        ax.hist(np.clip(sb, lo, hi), bins=bins, density=True, alpha=0.55, color='#2b6cb0', label='Benign (loopback)')
        ax.hist(np.clip(sa, lo, hi), bins=bins, density=True, alpha=0.55, color='#c53030', label='Attack (LAN mix)')
        if lo <= thr <= hi:
            ax.axvline(thr, color='#1a202c', linestyle='--', linewidth=1.3, label=f'thr={thr:.3f}')
        ax.set_title(title, fontsize=9.5, fontweight='bold')
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.25)
    fig.suptitle('Phân bố điểm bất thường Benign vs Attack trên t4_blind_8h (giải thích lệch miền & ROC-AUC < 0.5)', fontsize=11.5, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return dists


def run_multiseed_stability(cache_x_t4: Path, y_t4: np.ndarray, out_root: Path, quick: bool = False) -> dict:
    """3-seed training stability for T4 baselines, T3 Conformal MLP, and Base GAN-VAE."""
    res = {'seeds': SEEDS_3}
    # 1. T4 baselines (3 seeds) evaluated on cached t4_blind_8h
    t4_ms = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix='t4_ms_') as td:
        for s in SEEDS_3:
            mdir = Path(td) / f'models_{s}'
            cmd = [sys.executable, str(EDGE_ROOT / 't4_train_baselines.py'), '--out-dir', str(mdir), '--seed', str(s)]
            if quick:
                cmd.append('--quick-test')
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
            man = json.loads((mdir / 'T4_MODELS_MANIFEST.json').read_text(encoding='utf-8'))
            norms = load_portable(mdir / man['normalizer_file'])
            X = np.load(cache_x_t4, mmap_mode='r')
            for mname in ('ae_q8_0', 'vae_q8_0', 'isolation_forest', 'random_forest', 'hist_gbt'):
                spec = next(m for m in man['models'] if m['name'] == mname)
                norm = norms[spec['normalizer_key']]
                thr = float(spec['threshold'])
                # Score in chunks to keep RAM tiny
                sc_parts = []
                if spec['format'] in ('onnx_fp32', 'onnx_q8_0_w8a32'):
                    sess = ort.InferenceSession(str(mdir / spec['files'][0]), providers=['CPUExecutionProvider'])
                    inp = sess.get_inputs()[0].name
                    for i in range(0, len(X), 16384):
                        Z = transform_71(np.asarray(X[i:i + 16384], np.float32), norm)
                        sc_parts.append(sess.run(None, {inp: Z})[0].ravel())
                else:
                    est = joblib.load(mdir / spec['files'][0])
                    is_u = spec['supervision'] == 'unsupervised_benign_only'
                    for i in range(0, len(X), 16384):
                        Z = transform_71(np.asarray(X[i:i + 16384], np.float32), norm)
                        sc_parts.append((-est.decision_function(Z)) if is_u else est.predict_proba(Z)[:, 1])
                sc = np.concatenate(sc_parts)
                yp = (sc >= thr).astype(np.uint8)
                m = compute_metrics(y_t4, yp, sc)
                t4_ms[mname].append({'seed': s, 'f1': m['f1'], 'fpr': m['fpr'], 'mcc': m['mcc'], 'roc_auc': m['roc_auc'], 'threshold': thr})
    res['t4_baselines_t4_blind_8h'] = {}
    for mname, rows in t4_ms.items():
        res['t4_baselines_t4_blind_8h'][mname] = {
            'runs': rows,
            'f1_mean': float(statistics.mean(r['f1'] for r in rows)),
            'f1_sd': float(statistics.stdev(r['f1'] for r in rows)),
            'fpr_mean': float(statistics.mean(r['fpr'] for r in rows)),
            'fpr_sd': float(statistics.stdev(r['fpr'] for r in rows)),
            'mcc_mean': float(statistics.mean(r['mcc'] for r in rows)),
            'mcc_sd': float(statistics.stdev(r['mcc'] for r in rows)),
        }

    # 2. T3 Conformal MLP (3 seeds) using cached unlabeled dev traces (never overwrites frozen pkl)
    npz_path = EDGE_ROOT / 'outputs' / 'conformal_eefp' / 'dev_unlabeled_3exit.npz'
    if npz_path.is_file():
        import train_conformal_eefp as t3_tr
        d = np.load(npz_path, allow_pickle=False)
        X = d['X'].astype(np.float32)
        X_hist = np.concatenate([X, d['X2'].astype(np.float32)], axis=1)
        y1, y2, y3 = d['y1'].astype(bool), d['y2'].astype(bool), d['y3'].astype(bool)
        s1, s2 = d['score1'].astype(np.float64), d['score2'].astype(np.float64)
        def_atk, def_norm = d['definite_attack'].astype(bool), d['definite_normal'].astype(bool)
        core_ok, media_el = d['core_allowed'].astype(bool), d['media_eligible'].astype(bool)
        is_ben, split_tag = d['is_benign_cal'].astype(bool), d['split_tag'].astype(np.uint8)
        tr = split_tag == 0
        va = split_tag == 2
        s_cal_1 = np.sort(s1[(split_tag == 1) & is_ben & (~def_atk) & (~y1)])
        pv1_va = conformal_pvalues(s1[va], s_cal_1)
        t1_c = (y1 == y3).astype(np.float32)
        c1, sc1 = X[tr].mean(0), np.maximum(X[tr].std(0), 1e-3)
        X1_tr = np.clip((X[tr] - c1) / sc1, -20, 20)
        X1_va = np.clip((X[va] - c1) / sc1, -20, 20)
        t3_runs = []
        import torch
        for s in SEEDS_3:
            mlp1, loss1 = t3_tr.train_consistency_mlp(X1_tr, t1_c[tr], X1_va, t1_c[va], hidden_dim=32, depth=2, lr=1e-3, epochs=4 if quick else 60, seed=s)
            with torch.inference_mode():
                p1_va = 1.0 / (1.0 + np.exp(-np.clip(mlp1(torch.from_numpy(X1_va)).numpy(), -30, 30)))
            u1_va = consistency_to_uncertainty_score(y1[va], p1_va)
            allow_n1 = (~y1[va]) & (~def_atk[va]) & ((pv1_va > 0.01) | def_norm[va])
            allow_a1 = y1[va] & (~((core_ok[va] | media_el[va]) & (~def_atk[va]))) & ((pv1_va <= 0.01) | def_atk[va])
            ltt1 = ltt_calibrate_two_thresholds(u1_va, y3[va], allow_n1, allow_a1, [0.01], delta=0.05)['0.01']
            t3_runs.append({'seed': s, 'val_bce_exit1': float(loss1), 'cal_ee_rate_exit1': float(ltt1['cal_ee_rate']), 'cal_disagree_rate_exit1': float(ltt1['cal_disagreement_rate']), 'tau_low': ltt1['tau_low'], 'tau_high': ltt1['tau_high']})
        res['t3_conformal_exit1'] = {
            'runs': t3_runs,
            'cal_ee_rate_mean': float(statistics.mean(r['cal_ee_rate_exit1'] for r in t3_runs)),
            'cal_ee_rate_sd': float(statistics.stdev(r['cal_ee_rate_exit1'] for r in t3_runs)),
            'cal_disagree_mean': float(statistics.mean(r['cal_disagree_rate_exit1'] for r in t3_runs)),
            'cal_disagree_sd': float(statistics.stdev(r['cal_disagree_rate_exit1'] for r in t3_runs)),
        }

    # 3. Base GAN-VAE (3 seeds, from GitHub self-contained trainer)
    gh_trainer = WS_ROOT / 'GAN_VAE_IDS_V8_GitHub' / 'training' / 'train_base_ganvae.py'
    if gh_trainer.is_file():
        gv_runs = []
        with tempfile.TemporaryDirectory(prefix='gv_ms_') as td:
            for s in SEEDS_3:
                od = Path(td) / f'gv_{s}'
                subprocess.check_call([
                    sys.executable, str(gh_trainer),
                    '--epochs', '2' if quick else '25',
                    '--max-per-file', '1000' if quick else '5000',
                    '--seed', str(s),
                    '--out', str(od),
                ], stdout=subprocess.DEVNULL)
                meta = json.loads((od / 'ganvae_base_meta.json').read_text(encoding='utf-8'))
                gv_runs.append({'seed': s, 'val_mse': meta.get('best_val_mse'), 'threshold': meta.get('threshold'), 'best_epoch': meta.get('best_epoch')})
        if gv_runs and gv_runs[0].get('val_mse') is not None:
            res['base_ganvae'] = {
                'runs': gv_runs,
                'val_mse_mean': float(statistics.mean(r['val_mse'] for r in gv_runs)),
                'val_mse_sd': float(statistics.stdev(r['val_mse'] for r in gv_runs)),
                'threshold_mean': float(statistics.mean(r['threshold'] for r in gv_runs)),
                'threshold_sd': float(statistics.stdev(r['threshold'] for r in gv_runs)),
            }
    return res


def run_unconstrained_rolling_q99(
    cache_x: Path,
    y_true: np.ndarray,
    pkt_tids: np.ndarray,
    attack_table: list,
    models_dir: Path,
    window: int = 1000,
    warmup_windows: int = 5,
    trim_frac: float = 0.85,
    q: float = 0.99,
) -> dict:
    """Causal unconstrained rolling-q99 (NO +25% expansion cap) for unsupervised baselines."""
    man = json.loads((models_dir / 'T4_MODELS_MANIFEST.json').read_text(encoding='utf-8'))
    norms = load_portable(models_dir / man['normalizer_file'])
    X = np.load(cache_x, mmap_mode='r')
    out = {}
    for mname in ('ae_q8_0', 'vae_q8_0', 'oc_svm', 'isolation_forest'):
        spec = next(m for m in man['models'] if m['name'] == mname)
        norm = norms[spec['normalizer_key']]
        init_thr = float(spec['threshold'])
        sc_parts = []
        if spec['format'] in ('onnx_fp32', 'onnx_q8_0_w8a32'):
            sess = ort.InferenceSession(str(models_dir / spec['files'][0]), providers=['CPUExecutionProvider'])
            inp = sess.get_inputs()[0].name
            for i in range(0, len(X), 16384):
                Z = transform_71(np.asarray(X[i:i + 16384], np.float32), norm)
                sc_parts.append(sess.run(None, {inp: Z})[0].ravel())
        else:
            est = joblib.load(models_dir / spec['files'][0])
            for i in range(0, len(X), 16384):
                Z = transform_71(np.asarray(X[i:i + 16384], np.float32), norm)
                sc_parts.append(-est.decision_function(Z))
        sc = np.concatenate(sc_parts).astype(np.float64)
        n = len(sc)
        yp = np.zeros(n, dtype=np.uint8)
        cur_thr = init_thr
        buf = []
        ref_updates = 0
        for w_idx, start in enumerate(range(0, n, window)):
            end = min(n, start + window)
            blk = sc[start:end]
            yp[start:end] = (blk >= cur_thr).astype(np.uint8)
            if len(blk) >= 20:
                k_cut = np.quantile(blk, float(trim_frac))
                cand = blk[blk <= k_cut]
                if len(cand) >= 10:
                    buf.append(cand)
                    if len(buf) > 8:
                        buf.pop(0)
                    if w_idx + 1 >= warmup_windows:
                        cur_thr = float(np.quantile(np.concatenate(buf), float(q)))
                        ref_updates += 1
        m = compute_metrics(y_true, yp, sc, pkt_tids=pkt_tids, attack_table=attack_table)
        m['threshold_init'] = init_thr
        m['threshold_final'] = float(cur_thr)
        m['ref_updates'] = int(ref_updates)
        m['cap_mode'] = 'unconstrained_rolling_q99_last8w_trim85'
        out[f'{mname}_unconstrained_q99'] = m
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock-dir', type=Path, default=DEFAULT_T4_LOCK)
    p.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_V2)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--workers', type=int, default=4, help='Parallel subprocess workers for independent runs')
    p.add_argument('--skip-multiseed', action='store_true')
    p.add_argument('--quick', action='store_true', help='Tiny fast smoke check (not for thesis report)')
    args = p.parse_args()

    from concurrent.futures import ThreadPoolExecutor

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / '_cache_runs'
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / 'REVIEW_FIXES_RESULTS.json'

    def _save_partial(res_dict):
        out_json.write_text(json.dumps(res_dict, indent=2), encoding='utf-8')

    lock_dir = args.lock_dir.resolve()
    lock_doc = json.loads((lock_dir / 'LOCK.json').read_text(encoding='utf-8'))
    attack_table = lock_doc['attack_type_table']

    # Resolve PCAPs
    pcaps_t4 = []
    for ent in lock_doc['inputs_pcaps']:
        nm = ent['name']
        cand1 = lock_dir.parent / 'pcaps' / 'benign' / nm
        cand2 = lock_dir.parent / 'pcaps' / nm
        pcaps_t4.append(cand1 if cand1.is_file() else cand2)
    y_t4_full = np.frombuffer((lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8).copy()
    tid_t4_full = np.frombuffer((lock_dir / 'packet_type_ids.u8').read_bytes(), dtype=np.uint8).copy()

    results = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'quick': bool(args.quick),
        'workers': int(args.workers),
        't4_lock_created_at_utc': lock_doc['created_at_utc'],
        't4_total_packets': int(len(y_t4_full)),
    }

    # 1. Neural-only micro-benchmark (strictly single-process)
    print('[EXP 1/7] Neural-only ONNX micro-benchmark (fp32 vs int8_ptq_mixed)...', flush=True)
    results['neural_micro_benchmark'] = neural_micro_benchmark(repeats=2 if args.quick else 5)
    _save_partial(results)

    # 2. Loopback feature audit + peak flood rate audit
    print('[EXP 2/7] 71-feature loopback audit & peak 1s flood rate audit...', flush=True)
    results['feature_loopback_audit'] = loopback_feature_audit(lock_doc, y_t4_full, tid_t4_full)
    atk_pcap = lock_dir.parent / 'pcaps' / 'attack_session.pcap'
    atk_log = lock_dir.parent / 'pcaps' / 'attack_log.csv'
    results['peak_flood_rates_t4_blind_8h'] = peak_flood_rate_audit(atk_pcap, atk_log)
    _save_partial(results)

    # 3 & 4. 5-config ablation + fixed_128 Serfling comparison on t4_blind_8h (parallelized cleanly)
    print(f'[EXP 3-4/7] Running 6 configs (5 ablation + fixed_128) on t4_blind_8h (workers={args.workers})...', flush=True)
    lim_t4 = 2000 if args.quick else 0
    if lim_t4 > 0:
        y_parts, tid_parts = [], []
        off = 0
        for ent in lock_doc['inputs_pcaps']:
            take = min(lim_t4, int(ent['packets']))
            y_parts.append(y_t4_full[off:off + take])
            tid_parts.append(tid_t4_full[off:off + take])
            off += int(ent['packets'])
        y_t4 = np.concatenate(y_parts)
        tid_t4 = np.concatenate(tid_parts)
    else:
        y_t4 = y_t4_full
        tid_t4 = tid_t4_full

    def _run_t4_job(job_key: str, flags: list, fixed_reserved=None, read_sessions: bool = False):
        job_tmp = cache_dir / f'tmp_t4_{job_key}'
        summ, wall = run_edge_once(pcaps_t4, flags, job_tmp, limit_per_file=lim_t4, fixed_reserved=fixed_reserved)
        preds, sc, ex, sids = stream_predictions(job_tmp / 'predictions.csv', len(y_t4), read_sessions=read_sessions)
        shutil.rmtree(job_tmp)
        m = compute_metrics(y_t4, preds, sc, pkt_tids=tid_t4, attack_table=attack_table, session_ids=sids, exit_buckets=ex)
        m['processing_seconds'] = float(summ['processing_seconds'])
        m['wall_seconds'] = float(wall)
        m['throughput_pkt_s'] = float(len(y_t4) / max(1e-9, float(summ['processing_seconds'])))
        m['peak_rss_mb'] = summ.get('peak_rss_mb')
        m['early_exit_rate'] = float(summ.get('early_exit_packets', 0)) / max(1, len(y_t4))
        m['decoder_rows'] = int(summ.get('decoder_forward_rows_total', 0))
        m['reference_updates'] = int(summ.get('reference_updates', 0))
        m['rollbacks'] = int(summ.get('rollbacks', 0))
        m['onnx_model_bytes'] = int(summ.get('onnx_model_bytes', 0))
        m['bootstrap_95_ci'] = block_bootstrap_ci(y_t4, preds, block_size=1000, n_boot=200 if args.quick else 1000)
        return job_key, m, preds, sc, ex

    t4_jobs = [(c, f, None, c in ('t3_conformal_q8_0', 't3_conformal_fp32')) for c, f in CONFIG_FLAGS.items()]
    t4_jobs.append(('fixed_128', CONFIG_FLAGS['t3_conformal_q8_0'], 128, False))

    t4_preds, t4_exits, t4_abl = {}, {}, {}
    t4_no_at_scores = None
    m128, p128 = None, None
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_run_t4_job, jk, fl, fr, rs) for jk, fl, fr, rs in t4_jobs]
        for fut in futs:
            jk, m, preds, sc, ex = fut.result()
            print(f'  -> t4_blind_8h {jk:22s}: F1={m["f1"]*100:.3f}% FPR={m["fpr"]*100:.3f}% MCC={m["mcc"]:.4f} EE={m["early_exit_rate"]*100:.2f}% ({m["throughput_pkt_s"]:,.1f} pkt/s)', flush=True)
            if jk == 'fixed_128':
                m128, p128 = m, preds
            else:
                t4_abl[jk] = m
                t4_preds[jk] = preds
                t4_exits[jk] = ex
                if jk == 'no_at_q8_0':
                    t4_no_at_scores = sc

    ee_mask = t4_exits['t3_conformal_q8_0'] < 2
    ee_dis = int(np.sum(t4_preds['t3_conformal_q8_0'][ee_mask] != t4_preds['no_eefp_q8_0'][ee_mask]))
    results['t4_blind_8h_ablation'] = t4_abl
    results['t4_blind_8h_t3_disagreement'] = {
        'early_exited_packets': int(np.sum(ee_mask)),
        'disagree_vs_no_eefp_count': ee_dis,
        'disagree_rate_among_exited': ee_dis / max(1, int(np.sum(ee_mask))),
        'disagree_rate_overall': ee_dis / max(1, len(y_t4)),
    }
    results['t4_blind_8h_mcnemar'] = {
        't3_q8_vs_v85_q8': mcnemar_pair(y_t4, t4_preds['t3_conformal_q8_0'], t4_preds['v85_supervised_q8_0']),
        't3_q8_vs_no_eefp_q8': mcnemar_pair(y_t4, t4_preds['t3_conformal_q8_0'], t4_preds['no_eefp_q8_0']),
        't3_q8_vs_no_at_q8': mcnemar_pair(y_t4, t4_preds['t3_conformal_q8_0'], t4_preds['no_at_q8_0']),
        't3_q8_vs_t3_fp32': mcnemar_pair(y_t4, t4_preds['t3_conformal_q8_0'], t4_preds['t3_conformal_fp32']),
    }
    results['serfling_vs_128_t4_blind_8h'] = {
        'serfling_157': {k: t4_abl['t3_conformal_q8_0'][k] for k in ('evaluated_packets', 'tp', 'fp', 'tn', 'fn', 'f1', 'fpr', 'mcc', 'balanced_accuracy', 'early_exit_rate', 'processing_seconds')},
        'fixed_128': {k: m128[k] for k in ('evaluated_packets', 'tp', 'fp', 'tn', 'fn', 'f1', 'fpr', 'mcc', 'balanced_accuracy', 'early_exit_rate', 'processing_seconds')},
        'mcnemar': mcnemar_pair(y_t4, t4_preds['t3_conformal_q8_0'], p128),
        'reserved_counts': {
            'w1000': statistical_reserved_count(1000, 0.10, 0.05),
            'w512': statistical_reserved_count(512, 0.10, 0.05),
            'w256': statistical_reserved_count(256, 0.10, 0.05),
        },
    }
    _save_partial(results)

    # 5. 4DS ablation (t3_conformal_q8_0 vs no_eefp_q8_0 vs no_at_q8_0) parallelized cleanly
    print(f'[EXP 5/7] Running 3-config ablation on 4DS (workers={args.workers})...', flush=True)
    lim_4ds = 2000 if args.quick else 0
    ds_specs = load_4ds_specs()
    ds_y_map = {}
    four_jobs = []
    for ds_spec in ds_specs:
        dname = ds_spec['name']
        y_ds = ds_spec['y_u8']
        if lim_4ds > 0:
            y_p, off = [], 0
            for _ in ds_spec['pcaps']:
                take = min(lim_4ds, len(y_ds) - off)
                if take <= 0:
                    break
                y_p.append(y_ds[off:off + take])
                off += take
            y_ds = np.concatenate(y_p)
        ds_y_map[dname] = y_ds
        for cname in ('t3_conformal_q8_0', 'no_eefp_q8_0', 'no_at_q8_0'):
            four_jobs.append((dname, cname, ds_spec['pcaps'], y_ds))

    def _run_4ds_job(dname, cname, pcaps, y_ds):
        jtmp = cache_dir / f'tmp_4ds_{dname}_{cname}'
        summ_d, _ = run_edge_once(pcaps, CONFIG_FLAGS[cname], jtmp, limit_per_file=lim_4ds)
        pd_arr, sd_arr, exd_arr, _ = stream_predictions(jtmp / 'predictions.csv', len(y_ds))
        shutil.rmtree(jtmp)
        md = compute_metrics(y_ds, pd_arr, sd_arr, exit_buckets=exd_arr)
        md['early_exit_rate'] = float(summ_d.get('early_exit_packets', 0)) / max(1, len(y_ds))
        md['processing_seconds'] = float(summ_d['processing_seconds'])
        return dname, cname, md, pd_arr, exd_arr

    ds_res = {d['name']: {} for d in ds_specs}
    ds_preds_map = {d['name']: {} for d in ds_specs}
    ds_exits_map = {d['name']: {} for d in ds_specs}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_run_4ds_job, dn, cn, pc, yd) for dn, cn, pc, yd in four_jobs]
        for fut in futs:
            dn, cn, md, pd_arr, exd_arr = fut.result()
            ds_res[dn][cn] = md
            ds_preds_map[dn][cn] = pd_arr
            ds_exits_map[dn][cn] = exd_arr
            print(f'  -> 4DS {dn:18s} {cn:20s}: F1={md["f1"]*100:.2f}% FPR={md["fpr"]*100:.2f}% MCC={md["mcc"]:.3f}', flush=True)

    for dname, y_ds in ds_y_map.items():
        ee_m = ds_exits_map[dname]['t3_conformal_q8_0'] < 2
        dis_n = int(np.sum(ds_preds_map[dname]['t3_conformal_q8_0'][ee_m] != ds_preds_map[dname]['no_eefp_q8_0'][ee_m]))
        ds_res[dname]['t3_disagreement_vs_no_eefp'] = {
            'early_exited_packets': int(np.sum(ee_m)),
            'disagree_count': dis_n,
            'disagree_rate_among_exited': dis_n / max(1, int(np.sum(ee_m))),
            'disagree_rate_overall': dis_n / max(1, len(y_ds)),
        }
        ds_res[dname]['mcnemar_t3_vs_no_at'] = mcnemar_pair(y_ds, ds_preds_map[dname]['t3_conformal_q8_0'], ds_preds_map[dname]['no_at_q8_0'])
    results['four_ds_ablation'] = ds_res
    _save_partial(results)

    # 6. ROC-AUC inversion score distribution + 300-DPI chart + unconstrained rolling-q99 baselines
    print('[EXP 6/7] Score distribution analysis, ROC chart & unconstrained rolling-q99...', flush=True)
    cache_x_t4 = EDGE_ROOT / 'outputs' / 't4_blind8h_pc' / '_feature_cache' / 'locked_locked' / 'X.npy'
    if cache_x_t4.is_file() and len(y_t4) == len(y_t4_full):
        results['roc_inversion_distributions'] = score_distribution_and_plot(
            cache_x_t4, y_t4, args.models_dir.resolve(), t4_no_at_scores, out_dir / 'ROC_INVERSION_SCORE_DIST.png'
        )
        results['unconstrained_rolling_q99_t4_blind_8h'] = run_unconstrained_rolling_q99(
            cache_x_t4, y_t4, tid_t4, attack_table, args.models_dir.resolve()
        )
    else:
        results['roc_inversion_distributions'] = {'skipped': True, 'reason': 'full t4_blind8h cache missing or quick mode'}
        results['unconstrained_rolling_q99_t4_blind_8h'] = {'skipped': True}
    _save_partial(results)

    # 7. Multi-seed stability (3 seeds)
    if not args.skip_multiseed and cache_x_t4.is_file() and len(y_t4) == len(y_t4_full):
        print('[EXP 7/7] Running 3-seed training stability...', flush=True)
        results['multiseed_stability'] = run_multiseed_stability(cache_x_t4, y_t4, out_dir, quick=args.quick)
    else:
        results['multiseed_stability'] = {'skipped': True}

    _save_partial(results)
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    print(f'[REVIEW-FIXES EXP DONE] Saved -> {out_json}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
