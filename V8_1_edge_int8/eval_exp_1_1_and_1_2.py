# -*- coding: utf-8 -*-
"""Pre-Locked Evaluation of Physical Control Experiments 1.1 & 1.2 (Torch-free).

Evaluates the two locked Raspberry Pi 4 physical control captures WITHOUT modifying
any model weights, thresholds, or frozen runtime code:
  - Exp 1.1 (`exp_1_1_lan_benign_locked`): Non-loopback LAN benign control (wlan0, EN10MB,
    10 Windows paho-mqtt clients, 50 flows, 9,230 packets, 100% benign).
  - Exp 1.2 (`exp_1_2_interleaved_locked`): Interleaved continuous 24-sensor benign traffic
    with 8 short 15s attack bursts separated by 60s quiet gaps (187,989 packets, 10.39% benign).

Outputs fresh `EXP_1_1_1_2_REPORT.json` and `EXP_1_1_1_2_REPORT.md` to `--out` and deletes
temporary `predictions.csv` files after streaming metrics.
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
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_t2_locked import verify_lock
from t4_feature_extract import extract_pcaps_to_features

DEFAULT_EXP11_LOCK = T2_ROOT / 'exp_1_1_lan_benign_locked'
DEFAULT_EXP12_LOCK = T2_ROOT / 'exp_1_2_interleaved_locked'
DEFAULT_EXP12_LOG = T2_ROOT / 'exp_1_2_attack_logs' / 'attack_log.csv'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'exp_1_1_1_2_eval'
DEFAULT_TIME_TOL = 2.0

CONFIGS = {
    't3_conformal_q8_0': [
        '--precision', 'int8_ptq_mixed',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
    ],
    't3_conformal_fp32': [
        '--precision', 'fp32',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
    ],
    'no_at_q8_0': [
        '--precision', 'int8_ptq_mixed',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--fixed',
    ],
    'v853_at_v2_q8_0': [
        '--precision', 'int8_ptq_mixed',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--at-v2',
        '--max-packets', '512', '--max-buffer-seconds', '10.0',
    ],
    'v853_at_v2_fp32': [
        '--precision', 'fp32',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--at-v2',
        '--max-packets', '512', '--max-buffer-seconds', '10.0',
    ],
}

FEATURE_COLS = (
    (0, 'canonical.frame.len'),
    (1, 'canonical.ip.len'),
    (13, 'tcp.window'),
    (69, 'flow.unique_windows'),
)


def _exit_bucket(scorer: str) -> int:
    s = scorer or ''
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 0
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 1
    return 2


def _cm_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    tnr = tn / (tn + fp) if (tn + fp) else None
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    bal_acc = 0.5 * ((rec or 0.0) + (tnr or 0.0)) if (rec is not None and tnr is not None) else None
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    return {
        'total_packets': int(n),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'attack_rate': float((tp + fn) / n) if n else 0.0,
        'precision': float(prec) if prec is not None else None,
        'recall': float(rec) if rec is not None else None,
        'f1': float(f1) if f1 is not None else None,
        'fpr': float(fpr) if fpr is not None else None,
        'mcc': float(mcc),
        'balanced_accuracy': float(bal_acc) if bal_acc is not None else None,
    }


def _load_attack_events(csv_path: Path) -> list:
    events = []
    with csv_path.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            events.append({
                'attack_id': int(row['attack_id']),
                'attack_type': row['attack_type'].strip(),
                'start_epoch': float(row['start_epoch']),
                'end_epoch': float(row['end_epoch']),
            })
    events.sort(key=lambda e: e['start_epoch'])
    return events


def _run_edge(pcap_paths: list, flags: list, tmp_dir: Path, no_freeze_path: Path) -> tuple:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    cmd = [
        sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'),
        '--pcap', *[str(p) for p in pcap_paths],
        '--ort-threads', '1',
        '--freeze-marker', str(no_freeze_path),
        '--out', str(tmp_dir),
        *flags,
    ]
    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    summary = json.loads((tmp_dir / 'summary.json').read_text(encoding='utf-8'))
    return summary, wall


def _lan_feature_stats(pcap_path: Path) -> dict:
    X, extract_s = extract_pcaps_to_features([pcap_path], window_size=1000)
    stats = {}
    for col_idx, col_name in FEATURE_COLS:
        vals = X[:, col_idx].astype(np.float64)
        p10, p50, p90 = [float(v) for v in np.quantile(vals, [0.1, 0.5, 0.9])]
        stats[col_name] = {
            'lan_benign_p10_p50_p90': [p10, p50, p90],
            'min': float(np.min(vals)),
            'max': float(np.max(vals)),
            'mean': float(np.mean(vals)),
        }
    ref_path = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json'
    if ref_path.is_file():
        ref = json.loads(ref_path.read_text(encoding='utf-8'))
        t4_dist = ref.get('feature_loopback_audit', {}).get('t4_blind_8h_distribution_sample', {})
        for _, col_name in FEATURE_COLS:
            if col_name in t4_dist:
                stats[col_name]['t4_loopback_benign_p10_p50_p90'] = t4_dist[col_name].get('benign_loopback_p10_p50_p90')
                stats[col_name]['t4_lan_attack_p10_p50_p90'] = t4_dist[col_name].get('lan_attack_p10_p50_p90')
    return {
        'n_packets': int(X.shape[0]),
        'n_features': int(X.shape[1]),
        'extract_seconds': round(extract_s, 4),
        'features': stats,
    }


def _eval_exp11(lock_doc: dict, lock_dir: Path, out_dir: Path, no_freeze: Path) -> dict:
    pcap = Path(lock_doc['inputs_pcaps'][0]['file'])
    expected_n = int(lock_doc['total_packets'])
    y_true = np.frombuffer((lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
    if len(y_true) != expected_n or int(np.sum(y_true != 0)) != 0:
        raise RuntimeError('Exp 1.1 packet_labels.u8 must be 100% benign (0) and match total_packets')

    feat_stats = _lan_feature_stats(pcap)
    results = {}

    for cfg_name, flags in CONFIGS.items():
        tmp_dir = out_dir / f'_tmp_exp11_{cfg_name}'
        print(f'[EXP1.1] Running {cfg_name} on {pcap.name} ({expected_n:,} pkts)...', flush=True)
        summary, wall = _run_edge([pcap], flags, tmp_dir, no_freeze)
        pred_csv = tmp_dir / 'predictions.csv'

        win_counts = defaultdict(lambda: {'packets': 0, 'fp': 0, 'tn': 0, 'ref_gens': set()})
        exit_counts = {0: [0, 0], 1: [0, 0], 2: [0, 0]}  # fp, tn
        fp_total = 0
        tn_total = 0
        idx = 0
        with pred_csv.open('r', encoding='utf-8', newline='') as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            i_p = hdr.index('operational_attack')
            i_w = hdr.index('window')
            i_rg = hdr.index('reference_generation')
            i_sc = hdr.index('scorer')
            for row in rdr:
                yp = 1 if int(row[i_p]) == 1 else 0
                w = int(row[i_w])
                rg = int(row[i_rg])
                eb = _exit_bucket(row[i_sc])
                if yp == 1:
                    fp_total += 1
                    win_counts[w]['fp'] += 1
                    exit_counts[eb][0] += 1
                else:
                    tn_total += 1
                    win_counts[w]['tn'] += 1
                    exit_counts[eb][1] += 1
                win_counts[w]['packets'] += 1
                win_counts[w]['ref_gens'].add(rg)
                idx += 1
        if idx != expected_n:
            raise RuntimeError(f'Exp 1.1 row mismatch for {cfg_name}: {idx} != {expected_n}')
        shutil.rmtree(tmp_dir)

        per_window = []
        warm_fp = warm_n = post_fp = post_n = 0
        for w in sorted(win_counts.keys()):
            d = win_counts[w]
            pkts = d['packets']
            wfp = d['fp']
            wtn = d['tn']
            per_window.append({
                'window': int(w),
                'packets': int(pkts),
                'fp': int(wfp),
                'tn': int(wtn),
                'fpr': float(wfp / pkts) if pkts else 0.0,
                'ref_generations': sorted(int(g) for g in d['ref_gens']),
            })
            if w <= 5:
                warm_fp += wfp
                warm_n += pkts
            else:
                post_fp += wfp
                post_n += pkts

        per_exit = {}
        for eb, name in ((0, 'exit1'), (1, 'exit2'), (2, 'exit3')):
            efp, etn = exit_counts[eb]
            etot = efp + etn
            per_exit[name] = {
                'total_packets': int(etot),
                'share_pct': float(etot / expected_n * 100.0) if expected_n else 0.0,
                'fp': int(efp),
                'tn': int(etn),
                'fpr': float(efp / etot) if etot else None,
            }

        proc_s = float(summary.get('processing_seconds', wall))
        ee_pkts = exit_counts[0][0] + exit_counts[0][1] + exit_counts[1][0] + exit_counts[1][1]
        results[cfg_name] = {
            'total_packets': int(expected_n),
            'tp': 0,
            'fp': int(fp_total),
            'tn': int(tn_total),
            'fn': 0,
            'overall_fpr': float(fp_total / expected_n) if expected_n else 0.0,
            'ee_pct': float(ee_pkts / expected_n * 100.0) if expected_n else 0.0,
            'warmup_w1_w5': {
                'packets': int(warm_n),
                'fp': int(warm_fp),
                'tn': int(warm_n - warm_fp),
                'fpr': float(warm_fp / warm_n) if warm_n else None,
            },
            'post_warmup_w6_plus': {
                'packets': int(post_n),
                'fp': int(post_fp),
                'tn': int(post_n - post_fp),
                'fpr': float(post_fp / post_n) if post_n else None,
            },
            'per_window': per_window,
            'per_exit': per_exit,
            'reference_updates': int(summary.get('reference_updates', 0)),
            'rollbacks': int(summary.get('rollbacks', 0)),
            'warmup_windows': int(summary.get('warmup_windows', 0)),
            'warmup_alerts': int(summary.get('warmup_alerts', 0)),
            'onnx_model_bytes': int(summary.get('onnx_model_bytes', 0)),
            'processing_seconds': round(proc_s, 4),
            'wall_seconds': round(wall, 4),
            'throughput_pkt_s': round(expected_n / max(1e-9, proc_s), 2),
            'peak_rss_mb': float(summary.get('peak_rss_mb', 0.0)),
        }
        r = results[cfg_name]
        print(
            f"  [{cfg_name}] FP={r['fp']:,}/{expected_n:,} FPR={r['overall_fpr']*100:.3f}% "
            f"| W1-5={(r['warmup_w1_w5']['fpr'] or 0)*100:.3f}% | W6+={(r['post_warmup_w6_plus']['fpr'] or 0)*100:.3f}% "
            f"| EE={r['ee_pct']:.2f}% | ref_upd={r['reference_updates']} | {r['throughput_pkt_s']:.1f} pkt/s",
            flush=True,
        )

    return {
        'lock_created_at_utc': lock_doc.get('created_at_utc'),
        'pcap_sha256': lock_doc['inputs_pcaps'][0]['sha256'],
        'total_packets': int(expected_n),
        'total_flows': int(lock_doc['total_flows']),
        'feature_distributions': feat_stats,
        'configs': results,
    }


def _eval_exp12(lock_doc: dict, lock_dir: Path, attack_log_csv: Path, out_dir: Path,
                no_freeze: Path, time_tol: float) -> dict:
    pcap = Path(lock_doc['inputs_pcaps'][0]['file'])
    expected_n = int(lock_doc['total_packets'])
    attack_table = list(lock_doc['attack_type_table'])
    y_true = np.frombuffer((lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
    pkt_tids = np.frombuffer((lock_dir / 'packet_type_ids.u8').read_bytes(), dtype=np.uint8)
    if len(y_true) != expected_n or len(pkt_tids) != expected_n:
        raise RuntimeError('Exp 1.2 label array length mismatch vs total_packets')

    events = _load_attack_events(attack_log_csv)
    if len(events) != 8:
        raise RuntimeError(f'Expected 8 attack events in {attack_log_csv}, got {len(events)}')
    first_start = events[0]['start_epoch'] - time_tol
    last_end = events[-1]['end_epoch'] + time_tol

    def _in_burst(ts: float) -> bool:
        for ev in events:
            if ev['start_epoch'] - time_tol <= ts <= ev['end_epoch'] + time_tol:
                return True
        return False

    results = {}
    for cfg_name, flags in CONFIGS.items():
        tmp_dir = out_dir / f'_tmp_exp12_{cfg_name}'
        print(f'[EXP1.2] Running {cfg_name} on {pcap.name} ({expected_n:,} pkts)...', flush=True)
        summary, wall = _run_edge([pcap], flags, tmp_dir, no_freeze)
        pred_csv = tmp_dir / 'predictions.csv'

        y_pred = np.empty(expected_n, dtype=np.uint8)
        scores = np.empty(expected_n, dtype=np.float32)
        exits = np.empty(expected_n, dtype=np.uint8)
        flow_counts = defaultdict(lambda: [0, 0, 0])  # total, true_atk, pred_alert
        flow_type = {}
        # Benign quiet-gap vs during-burst breakdown
        gap_fp = gap_tn = burst_fp = burst_tn = 0
        pre_fp = pre_tn = mid_fp = mid_tn = post_fp = post_tn = 0

        idx = 0
        with pred_csv.open('r', encoding='utf-8', newline='') as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            i_p = hdr.index('operational_attack')
            i_s = hdr.index('score')
            i_sc = hdr.index('scorer')
            i_t = hdr.index('epoch_time')
            i_sid = hdr.index('session_id')
            for row in rdr:
                yp = 1 if int(row[i_p]) == 1 else 0
                yt = int(y_true[idx])
                ts = float(row[i_t])
                sid = row[i_sid]
                y_pred[idx] = yp
                scores[idx] = float(row[i_s])
                exits[idx] = _exit_bucket(row[i_sc])

                fc = flow_counts[sid]
                fc[0] += 1
                if yt == 1:
                    fc[1] += 1
                    tid = int(pkt_tids[idx])
                    if 0 < tid <= len(attack_table) and sid not in flow_type:
                        flow_type[sid] = attack_table[tid - 1]
                if yp == 1:
                    fc[2] += 1

                if yt == 0:
                    if _in_burst(ts):
                        if yp == 1:
                            burst_fp += 1
                        else:
                            burst_tn += 1
                    else:
                        if yp == 1:
                            gap_fp += 1
                        else:
                            gap_tn += 1
                        if ts < first_start:
                            if yp == 1:
                                pre_fp += 1
                            else:
                                pre_tn += 1
                        elif ts > last_end:
                            if yp == 1:
                                post_fp += 1
                            else:
                                post_tn += 1
                        else:
                            if yp == 1:
                                mid_fp += 1
                            else:
                                mid_tn += 1
                idx += 1
        if idx != expected_n:
            raise RuntimeError(f'Exp 1.2 row mismatch for {cfg_name}: {idx} != {expected_n}')
        shutil.rmtree(tmp_dir)

        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        m = _cm_metrics(tp, fp, tn, fn)

        pr_auc = float(average_precision_score(y_true, scores))
        pr_auc_ben = float(average_precision_score(1 - y_true, -scores))
        roc_auc = float(roc_auc_score(y_true, scores))

        per_attack = {}
        for tid_i, aname in enumerate(attack_table, start=1):
            mask = (y_true == 1) & (pkt_tids == tid_i)
            tot_a = int(np.sum(mask))
            tp_a = int(np.sum(y_pred[mask] == 1))
            per_attack[aname] = {
                'tp': tp_a,
                'fn': tot_a - tp_a,
                'total': tot_a,
                'recall': float(tp_a / tot_a) if tot_a else 0.0,
            }
        macro_rec = float(sum(v['recall'] for v in per_attack.values()) / len(per_attack))

        per_exit = {}
        for eb, ename in ((0, 'exit1'), (1, 'exit2'), (2, 'exit3')):
            em = exits == eb
            etp = int(np.sum((y_true[em] == 1) & (y_pred[em] == 1)))
            efp = int(np.sum((y_true[em] == 0) & (y_pred[em] == 1)))
            etn = int(np.sum((y_true[em] == 0) & (y_pred[em] == 0)))
            efn = int(np.sum((y_true[em] == 1) & (y_pred[em] == 0)))
            etot = etp + efp + etn + efn
            per_exit[ename] = {
                'total_packets': etot,
                'share_pct': float(etot / expected_n * 100.0) if expected_n else 0.0,
                'tp': etp, 'fp': efp, 'tn': etn, 'fn': efn,
                'benign_packets': efp + etn,
                'fpr': float(efp / (efp + etn)) if (efp + etn) else None,
                'recall': float(etp / (etp + efn)) if (etp + efn) else None,
            }
        ee_pkts = per_exit['exit1']['total_packets'] + per_exit['exit2']['total_packets']

        # Flow-level metrics (majority & any alert rules)
        ftp_maj = ffp_maj = ftn_maj = ffn_maj = 0
        ftp_any = ffp_any = ftn_any = ffn_any = 0
        flow_by_atk = defaultdict(lambda: {'total_flows': 0, 'detected_any': 0, 'detected_maj': 0})
        for sid, (ftot, fatk, fpred) in flow_counts.items():
            y_f = 1 if fatk > 0 else 0
            p_maj = 1 if fpred * 2 >= ftot else 0
            p_any = 1 if fpred >= 1 else 0
            if y_f == 1:
                ftp_maj += p_maj
                ffn_maj += 1 - p_maj
                ftp_any += p_any
                ffn_any += 1 - p_any
                at = flow_type.get(sid, 'other')
                flow_by_atk[at]['total_flows'] += 1
                flow_by_atk[at]['detected_any'] += p_any
                flow_by_atk[at]['detected_maj'] += p_maj
            else:
                ffp_maj += p_maj
                ftn_maj += 1 - p_maj
                ffp_any += p_any
                ftn_any += 1 - p_any

        proc_s = float(summary.get('processing_seconds', wall))
        results[cfg_name] = {
            **m,
            'pr_auc': pr_auc,
            'pr_auc_random_baseline': m['attack_rate'],
            'pr_auc_benign': pr_auc_ben,
            'roc_auc': roc_auc,
            'macro_recall_8': macro_rec,
            'ee_pct': float(ee_pkts / expected_n * 100.0) if expected_n else 0.0,
            'per_attack': per_attack,
            'per_exit': per_exit,
            'benign_phase_split': {
                'time_tolerance_s': float(time_tol),
                'quiet_gap_all': {
                    'fp': int(gap_fp), 'tn': int(gap_tn),
                    'benign_packets': int(gap_fp + gap_tn),
                    'fpr': float(gap_fp / (gap_fp + gap_tn)) if (gap_fp + gap_tn) else None,
                },
                'during_burst': {
                    'fp': int(burst_fp), 'tn': int(burst_tn),
                    'benign_packets': int(burst_fp + burst_tn),
                    'fpr': float(burst_fp / (burst_fp + burst_tn)) if (burst_fp + burst_tn) else None,
                },
                'pre_first_burst': {
                    'fp': int(pre_fp), 'tn': int(pre_tn),
                    'benign_packets': int(pre_fp + pre_tn),
                    'fpr': float(pre_fp / (pre_fp + pre_tn)) if (pre_fp + pre_tn) else None,
                },
                'inter_burst_gaps': {
                    'fp': int(mid_fp), 'tn': int(mid_tn),
                    'benign_packets': int(mid_fp + mid_tn),
                    'fpr': float(mid_fp / (mid_fp + mid_tn)) if (mid_fp + mid_tn) else None,
                },
                'post_last_burst': {
                    'fp': int(post_fp), 'tn': int(post_tn),
                    'benign_packets': int(post_fp + post_tn),
                    'fpr': float(post_fp / (post_fp + post_tn)) if (post_fp + post_tn) else None,
                },
            },
            'flow_level': {
                'majority': _cm_metrics(ftp_maj, ffp_maj, ftn_maj, ffn_maj),
                'any': _cm_metrics(ftp_any, ffp_any, ftn_any, ffn_any),
                'by_attack': {
                    k: {
                        **v,
                        'rate_any': float(v['detected_any'] / max(1, v['total_flows'])),
                        'rate_maj': float(v['detected_maj'] / max(1, v['total_flows'])),
                    }
                    for k, v in sorted(flow_by_atk.items())
                },
            },
            'reference_updates': int(summary.get('reference_updates', 0)),
            'rollbacks': int(summary.get('rollbacks', 0)),
            'warmup_windows': int(summary.get('warmup_windows', 0)),
            'warmup_alerts': int(summary.get('warmup_alerts', 0)),
            'onnx_model_bytes': int(summary.get('onnx_model_bytes', 0)),
            'processing_seconds': round(proc_s, 4),
            'wall_seconds': round(wall, 4),
            'throughput_pkt_s': round(expected_n / max(1e-9, proc_s), 2),
            'peak_rss_mb': float(summary.get('peak_rss_mb', 0.0)),
        }
        r = results[cfg_name]
        bs = r['benign_phase_split']
        print(
            f"  [{cfg_name}] F1={r['f1']*100:.3f}% Rec={r['recall']*100:.3f}% FPR={r['fpr']*100:.3f}% "
            f"MCC={r['mcc']:.4f} | Quiet-FPR={(bs['quiet_gap_all']['fpr'] or 0)*100:.3f}% "
            f"Burst-FPR={(bs['during_burst']['fpr'] or 0)*100:.3f}% | EE={r['ee_pct']:.2f}%",
            flush=True,
        )

    return {
        'lock_created_at_utc': lock_doc.get('created_at_utc'),
        'pcap_sha256': lock_doc['inputs_pcaps'][0]['sha256'],
        'total_packets': int(expected_n),
        'total_flows': int(lock_doc['total_flows']),
        'attack_type_table': attack_table,
        'attack_packets_by_type': lock_doc['attack_packets_by_type'],
        'time_tolerance_s': float(time_tol),
        'configs': results,
    }


def _pct(val) -> str:
    return 'N/A' if val is None else f'{val * 100.0:.3f}%'


def _write_markdown(report: dict, md_path: Path) -> None:
    lines = [
        '# Báo cáo Kiểm chứng Vật lý — Thí nghiệm 1.1 (LAN Benign) & 1.2 (Xen kẽ 8 đợt tấn công)',
        '',
        f"- **Thời điểm tạo:** `{report['created_at_utc']}`",
        '- **Giao thức:** Pre-locked `LOCK.json` verified trước khi chạy mô hình; không chỉnh ngưỡng/code sau khi khóa.',
        '- **Runtime:** `runtime/run.py`, `--ort-threads 1`, `--adaptive-behavior --continuous-stream` (`Q8_0 = W8A32`).',
        '',
        '## 1. Thí nghiệm 1.1 — LAN Benign Control (`wlan0`, `EN10MB`)',
        '',
        f"- **LOCK SHA-256 PCAP:** `{report['exp_1_1']['pcap_sha256']}`",
        f"- **Tổng gói / flows:** `{report['exp_1_1']['total_packets']:,}` gói / `{report['exp_1_1']['total_flows']}` flows (100% benign).",
        '',
        '| Cấu hình | FP / Tổng gói | Overall FPR | Warm-up (W1–W5) FPR | Post-warmup (W6+) FPR | EE% | Exit-1 FPR | Exit-2 FPR | Exit-3 FPR | Ref Upd | Throughput (pkt/s) | Peak RSS (MB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cfg in CONFIGS.keys():
        r = report['exp_1_1']['configs'][cfg]
        pe = r['per_exit']
        lines.append(
            f"| `{cfg}` | {r['fp']:,} / {r['total_packets']:,} | {_pct(r['overall_fpr'])} "
            f"| {_pct(r['warmup_w1_w5']['fpr'])} | {_pct(r['post_warmup_w6_plus']['fpr'])} "
            f"| {r['ee_pct']:.2f}% | {_pct(pe['exit1']['fpr'])} | {_pct(pe['exit2']['fpr'])} | {_pct(pe['exit3']['fpr'])} "
            f"| {r['reference_updates']} | {r['throughput_pkt_s']:.1f} | {r['peak_rss_mb']:.2f} |"
        )

    lines.extend([
        '',
        '### Phân phối 4 đặc trưng nhạy cảm TCP stack (LAN Benign vs Loopback Benign vs LAN Attack)',
        '',
        '| Đặc trưng | LAN Benign (p10 / p50 / p90) | T4 Loopback Benign (p10 / p50 / p90) | T4 LAN Attack (p10 / p50 / p90) |',
        '|---|---|---|---|',
    ])
    for _, cname in FEATURE_COLS:
        fd = report['exp_1_1']['feature_distributions']['features'][cname]
        lb = fd['lan_benign_p10_p50_p90']
        lo = fd.get('t4_loopback_benign_p10_p50_p90')
        la = fd.get('t4_lan_attack_p10_p50_p90')
        lo_s = f'{lo[0]:.1f} / {lo[1]:.1f} / {lo[2]:.1f}' if lo else 'N/A'
        la_s = f'{la[0]:.1f} / {la[1]:.1f} / {la[2]:.1f}' if la else 'N/A'
        lines.append(f'| `{cname}` | {lb[0]:.1f} / {lb[1]:.1f} / {lb[2]:.1f} | {lo_s} | {la_s} |')

    lines.extend([
        '',
        '## 2. Thí nghiệm 1.2 — Xen kẽ 24 sensor benign + 8 đợt tấn công 15s (nghỉ 60s)',
        '',
        f"- **LOCK SHA-256 PCAP:** `{report['exp_1_2']['pcap_sha256']}`",
        f"- **Tổng gói / flows:** `{report['exp_1_2']['total_packets']:,}` gói / `{report['exp_1_2']['total_flows']:,}` flows (`time_tolerance={report['exp_1_2']['time_tolerance_s']}s`).",
        '',
        '| Cấu hình | TP | FP | TN | FN | Prec | Rec | F1 | FPR | MCC | BalAcc | MacroRec(8) | PR-AUC | ROC-AUC | EE% |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for cfg in CONFIGS.keys():
        r = report['exp_1_2']['configs'][cfg]
        lines.append(
            f"| `{cfg}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
            f"| {_pct(r['precision'])} | {_pct(r['recall'])} | {_pct(r['f1'])} | {_pct(r['fpr'])} "
            f"| {r['mcc']:.4f} | {_pct(r['balanced_accuracy'])} | {_pct(r['macro_recall_8'])} "
            f"| {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['ee_pct']:.2f}% |"
        )

    lines.extend([
        '',
        '### Tách FPR benign: Khoảng nghỉ (Quiet-Gap) vs Trong đợt tấn công (During-Burst)',
        '',
        '| Cấu hình | Quiet-Gap All (FP/Ben) | Pre-Burst (FP/Ben) | Inter-Burst Gaps (FP/Ben) | Post-Burst (FP/Ben) | During-Burst (FP/Ben) | Flow-F1 (Maj) | Flow-F1 (Any) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for cfg in CONFIGS.keys():
        r = report['exp_1_2']['configs'][cfg]
        bs = r['benign_phase_split']
        fl = r['flow_level']
        lines.append(
            f"| `{cfg}` | {_pct(bs['quiet_gap_all']['fpr'])} ({bs['quiet_gap_all']['fp']:,}/{bs['quiet_gap_all']['benign_packets']:,}) "
            f"| {_pct(bs['pre_first_burst']['fpr'])} ({bs['pre_first_burst']['fp']:,}/{bs['pre_first_burst']['benign_packets']:,}) "
            f"| {_pct(bs['inter_burst_gaps']['fpr'])} ({bs['inter_burst_gaps']['fp']:,}/{bs['inter_burst_gaps']['benign_packets']:,}) "
            f"| {_pct(bs['post_last_burst']['fpr'])} ({bs['post_last_burst']['fp']:,}/{bs['post_last_burst']['benign_packets']:,}) "
            f"| {_pct(bs['during_burst']['fpr'])} ({bs['during_burst']['fp']:,}/{bs['during_burst']['benign_packets']:,}) "
            f"| {_pct(fl['majority']['f1'])} | {_pct(fl['any']['f1'])} |"
        )

    lines.extend([
        '',
        '### Recall theo 8 loại tấn công (Exp 1.2)',
        '',
        '| Kịch bản | Số gói tấn công | `t3_conformal_q8_0` | `t3_conformal_fp32` | `no_at_q8_0` | `v853_at_v2_q8_0` | `v853_at_v2_fp32` |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    for at in report['exp_1_2']['attack_type_table']:
        q8 = report['exp_1_2']['configs']['t3_conformal_q8_0']['per_attack'][at]
        fp32 = report['exp_1_2']['configs']['t3_conformal_fp32']['per_attack'][at]
        na = report['exp_1_2']['configs']['no_at_q8_0']['per_attack'][at]
        v8q = report['exp_1_2']['configs']['v853_at_v2_q8_0']['per_attack'][at]
        v8f = report['exp_1_2']['configs']['v853_at_v2_fp32']['per_attack'][at]
        lines.append(
            f"| `{at}` | {q8['total']:,} | {_pct(q8['recall'])} ({q8['tp']:,}/{q8['total']:,}) "
            f"| {_pct(fp32['recall'])} ({fp32['tp']:,}/{fp32['total']:,}) "
            f"| {_pct(na['recall'])} ({na['tp']:,}/{na['total']:,}) "
            f"| {_pct(v8q['recall'])} ({v8q['tp']:,}/{v8q['total']:,}) "
            f"| {_pct(v8f['recall'])} ({v8f['tp']:,}/{v8f['total']:,}) |"
        )

    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp11-lock', type=Path, default=DEFAULT_EXP11_LOCK)
    p.add_argument('--exp12-lock', type=Path, default=DEFAULT_EXP12_LOCK)
    p.add_argument('--exp12-log', type=Path, default=DEFAULT_EXP12_LOG)
    p.add_argument('--time-tolerance', type=float, default=DEFAULT_TIME_TOL)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    no_freeze = args.out / '_no_freeze_marker.json'

    lock11 = verify_lock(args.exp11_lock, None)
    lock12 = verify_lock(args.exp12_lock, args.exp12_log)

    exp11_res = _eval_exp11(lock11, args.exp11_lock, args.out, no_freeze)
    exp12_res = _eval_exp12(lock12, args.exp12_lock, args.exp12_log, args.out, no_freeze, args.time_tolerance)

    report = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'protocol': {
            'locked_before_model_run': True,
            'ort_threads': 1,
            'quantization_contract': 'Q8_0 block-wise W8A32 (dequantized to FP32 at runtime)',
            'time_tolerance_s_exp12': float(args.time_tolerance),
            'clock_offset_note': 'Pi 4 clock ~1.31-1.47s behind Windows PC clock across all 8 bursts',
        },
        'exp_1_1': exp11_res,
        'exp_1_2': exp12_res,
    }
    json_path = args.out / 'EXP_1_1_1_2_REPORT.json'
    md_path = args.out / 'EXP_1_1_1_2_REPORT.md'
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_markdown(report, md_path)
    print(f'[DONE] Wrote {json_path} and {md_path}', flush=True)


if __name__ == '__main__':
    main()
