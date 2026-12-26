# -*- coding: utf-8 -*-
"""Unified V8.5.3 Canonical Suite (Round 2 Review Option 1: V8.5.3 FP32 Primary).

Executes ALL core evaluations through the single canonical entry point
`V8_1_edge_int8/run_v8_edge.py` (which enforces `--early-session-alerts`,
`--preserve-unverified-source-alerts`, and `--early-probe-policy event`),
eliminating the `IDS2020` `8.34%` vs `7.28%` invocation mismatch and unifying
tables around `V8.5.3 FP32` (with `V8.5.3 Q8_0 (W8A32)` as compression counterpart
and canonical `V8.5.2+T3` as historical reference).

Outputs:
  - outputs/v853_unified_suite/V853_UNIFIED_SUITE.json
  - outputs/v853_unified_suite/V853_UNIFIED_SUITE.md
  - outputs/v853_unified_suite/exp13_fp32/ (retained for Exp 1.3 Exit-3 forensics)
  - outputs/v853_unified_suite/exp13_q8_0/ (retained for Exp 1.3 Exit-3 forensics)
"""
import argparse
import concurrent.futures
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
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'v853_unified_suite'

if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from t4_feature_extract import load_4ds_specs


def _exit_bucket(scorer: str) -> int:
    s = scorer or ''
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 0
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 1
    return 2


def _metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> dict:
    p = tp + fn
    n = tn + fp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / p if p > 0 else 0.0
    tnr = tn / n if n > 0 else 0.0
    fpr = fp / n if n > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    bal = 0.5 * (rec + tnr)
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'scored_packets': int(tp + fp + tn + fn),
        'precision': float(prec), 'recall': float(rec), 'f1': float(f1),
        'fpr': float(fpr), 'balanced_accuracy': float(bal), 'mcc': float(mcc),
    }


def _score_predictions(pred_csv: Path, y_true: np.ndarray, pkt_tids: np.ndarray = None,
                       attack_table: list = None, attack_windows: list = None) -> dict:
    n_exp = len(y_true)
    preds = np.empty(n_exp, dtype=np.uint8)
    exits = np.empty(n_exp, dtype=np.uint8)
    ts_arr = np.empty(n_exp, dtype=np.float64) if attack_windows is not None else None
    idx = 0
    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        i_p = hdr.index('operational_attack')
        i_sc = hdr.index('scorer')
        if attack_windows is not None:
            if 'epoch_time' in hdr:
                i_ts = hdr.index('epoch_time')
            elif 'timestamp' in hdr:
                i_ts = hdr.index('timestamp')
            else:
                raise RuntimeError(f'Missing timestamp column (epoch_time/timestamp) in {pred_csv}; got {hdr}')
        else:
            i_ts = -1
        for row in rdr:
            preds[idx] = 1 if int(row[i_p]) == 1 else 0
            exits[idx] = _exit_bucket(row[i_sc])
            if i_ts >= 0:
                ts_arr[idx] = float(row[i_ts])
            idx += 1
    if idx != n_exp:
        raise RuntimeError(f'Row mismatch in {pred_csv}: {idx} != {n_exp}')
    if ts_arr is not None and not np.all(np.isfinite(ts_arr)):
        raise RuntimeError(f'Non-finite timestamps parsed from {pred_csv}')

    valid = y_true != 255
    yt = y_true[valid]
    yp = preds[valid]
    ex = exits[valid]
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    out = _metrics_from_counts(tp, fp, tn, fn)
    out['total_packets'] = int(n_exp)
    out['ignored_label_255'] = int(n_exp - int(np.sum(valid)))

    # Scorer-bucket per-exit confusion matrix
    per_exit = {}
    for b, label in [(0, 'exit_1'), (1, 'exit_2'), (2, 'exit_3')]:
        m = (ex == b)
        etp = int(np.sum(m & (yt == 1) & (yp == 1)))
        efp = int(np.sum(m & (yt == 0) & (yp == 1)))
        etn = int(np.sum(m & (yt == 0) & (yp == 0)))
        efn = int(np.sum(m & (yt == 1) & (yp == 0)))
        total_b = int(np.sum(exits == b))
        per_exit[label] = {
            'total_packets_all': total_b,
            'share_all': float(total_b / max(1, n_exp)),
            **_metrics_from_counts(etp, efp, etn, efn),
        }
    out['per_exit_scorer'] = per_exit
    out['ee_scorer_rate'] = float(np.sum(exits < 2) / max(1, n_exp))

    # Macro-recall across attack types (when type IDs available)
    if pkt_tids is not None and attack_table:
        per_atk = {}
        recs = []
        for tid_idx, atype in enumerate(attack_table, start=1):
            m = valid & (y_true == 1) & (pkt_tids == tid_idx)
            cnt = int(np.sum(m))
            if cnt == 0:
                continue
            hit = int(np.sum(preds[m] == 1))
            r = float(hit / cnt)
            per_atk[atype] = {'total': cnt, 'detected': hit, 'recall': r}
            recs.append(r)
        out['per_attack_recall'] = per_atk
        out['macro_recall_by_attack'] = float(np.mean(recs)) if recs else None

    # Quiet vs burst FPR (for Exp 1.3): report BOTH exact [ws, we] (tol=0.0s) and expanded ±1.5s
    if attack_windows is not None and ts_arr is not None:
        for tol, suf in [(0.0, ''), (1.5, '_tol_1_5s')]:
            in_burst = np.zeros(n_exp, dtype=bool)
            for ws, we in attack_windows:
                in_burst |= (ts_arr >= (ws - tol)) & (ts_arr <= (we + tol))
            mb = valid & (y_true == 0) & in_burst
            mq = valid & (y_true == 0) & (~in_burst)
            q_fp = int(np.sum(preds[mq] == 1))
            q_n = int(np.sum(mq))
            b_fp = int(np.sum(preds[mb] == 1))
            b_n = int(np.sum(mb))
            out[f'quiet_benign{suf}'] = {
                'time_tolerance_seconds': tol,
                'fp': q_fp, 'tn': q_n - q_fp, 'total': q_n,
                'fpr': float(q_fp / max(1, q_n)),
            }
            out[f'burst_benign{suf}'] = {
                'time_tolerance_seconds': tol,
                'fp': b_fp, 'tn': b_n - b_fp, 'total': b_n,
                'fpr': float(b_fp / max(1, b_n)),
            }
    return out, preds, exits


def _run_canonical(pcaps: list, flags: list, out_dir: Path, no_freeze: Path) -> tuple:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        sys.executable, str(RUN_V8),
        '--pcap', *[str(p) for p in pcaps],
        '--ort-threads', '1',
        '--freeze-marker', str(no_freeze),
        '--out', str(out_dir),
        *flags,
    ]
    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
    return summary, wall


def _enrich_engine_stats(res: dict, summary: dict, wall: float) -> dict:
    n = max(1, int(summary.get('packets_emitted', res['total_packets'])))
    e1 = int(summary.get('v8_exit1_packets', 0))
    e2 = int(summary.get('v8_exit2_packets', 0))
    e3 = int(summary.get('v8_exit3_packets', 0))
    res.update({
        'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
        'ee_engine_rate': float((e1 + e2) / n),
        'decoder_forward_rows_total': int(summary.get('decoder_forward_rows_total', 0)),
        'reference_updates': int(summary.get('reference_updates', 0)),
        'rollbacks': int(summary.get('rollbacks', 0)),
        'warmup_windows': int(summary.get('warmup_windows', 0)),
        'warmup_alerts': int(summary.get('warmup_alerts', 0)),
        'onnx_model_bytes': int(summary.get('onnx_model_bytes', 0)),
        'wall_seconds': round(float(wall), 3),
        'throughput_pkt_s': round(float(n / max(1e-6, wall)), 2),
        'peak_rss_mb': summary.get('peak_rss_mb'),
    })
    return res


def _load_t4_blind_8h_spec() -> dict:
    lock_dir = T2_ROOT / 't4_blind_8h_eval_rpi4'
    unpacked = EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked'
    lock = json.loads((lock_dir / 'LOCK.json').read_text(encoding='utf-8'))
    pcaps = []
    for ent in lock['inputs_pcaps']:
        sub = (unpacked / 'pcaps' / 'benign' / ent['name']) if ent.get('role') == 'benign' else (unpacked / 'pcaps' / ent['name'])
        if not sub.is_file():
            raise FileNotFoundError(f'Missing unpacked t4_blind_8h PCAP: {sub}')
        pcaps.append(sub)
    y_true = np.fromfile(unpacked / 'locked' / 'packet_labels.u8', dtype=np.uint8)
    pkt_tids = np.fromfile(unpacked / 'locked' / 'packet_type_ids.u8', dtype=np.uint8)
    return {
        'pcaps': pcaps,
        'y_true': y_true,
        'pkt_tids': pkt_tids,
        'attack_table': list(lock['attack_type_table']),
        'packets': int(lock['total_packets']),
    }


def _load_exp_spec(lock_subdir: str, pcap_path: Path, attack_log_csv: Path = None) -> dict:
    lock_dir = T2_ROOT / lock_subdir
    lock = json.loads((lock_dir / 'LOCK.json').read_text(encoding='utf-8'))
    y_true = np.fromfile(lock_dir / 'packet_labels.u8', dtype=np.uint8)
    pkt_tids = np.fromfile(lock_dir / 'packet_type_ids.u8', dtype=np.uint8)
    atk_wins = None
    if attack_log_csv and attack_log_csv.is_file():
        atk_wins = []
        with attack_log_csv.open('r', encoding='utf-8', newline='') as f:
            for r in csv.DictReader(f):
                atk_wins.append((float(r['start_epoch']), float(r['end_epoch'])))
    return {
        'pcaps': [pcap_path],
        'y_true': y_true,
        'pkt_tids': pkt_tids,
        'attack_table': list(lock.get('attack_type_table', [])),
        'attack_windows': atk_wins,
        'packets': int(lock['total_packets']),
        'lock_created_at_utc': lock['created_at_utc'],
    }


def _load_t3_blind_reference() -> dict:
    out = {
        'per_exit_fpr_status': 'NOT_MEASURED_ON_PC_RAW_PCAPS_ON_RPI4',
        'note': (
            'Raw t3_blind PCAPs (1,069,467 pkts) reside on admin@Ras4 and are not mirrored locally. '
            'Overall metrics and engine exit counts are cited directly from archived Pi 4 JSON receipts.'
        ),
        'sources': {},
    }
    for label, rel in [
        ('v852_sub10fpr_rpi4', T2_ROOT / 't3_eval_v852_sub10fpr_rpi4' / 'T2_EVALUATION_REPORT.json'),
        ('conformal_blind_rpi4', T2_ROOT / 't3_eval_conformal_blind_rpi4' / 'T2_EVALUATION_REPORT.json'),
    ]:
        if rel.is_file():
            d = json.loads(rel.read_text(encoding='utf-8'))
            rows = []
            for r in d.get('runs', []):
                ov = r['overall']
                rows.append({
                    'precision_mode': r['precision_mode'],
                    'tp': ov['tp'], 'fp': ov['fp'], 'tn': ov['tn'], 'fn': ov['fn'],
                    'f1': ov['f1'], 'fpr': ov['fpr'], 'recall': ov['recall'],
                    'v8_exit1_packets': r['v8_exit1_packets'],
                    'v8_exit2_packets': r['v8_exit2_packets'],
                    'v8_exit3_packets': r['v8_exit3_packets'],
                    'early_exit_rate': r['early_exit_rate'],
                    'processing_seconds': r['processing_seconds'],
                    'throughput_pkt_s': r['throughput_pkt_s'],
                })
            out['sources'][label] = {
                'evaluated_at_utc': d.get('evaluated_at_utc'),
                'total_packets': d.get('total_packets'),
                'runs': rows,
            }
    return out


def _pool_4ds(ds_map: dict) -> dict:
    tp = sum(v['tp'] for v in ds_map.values())
    fp = sum(v['fp'] for v in ds_map.values())
    tn = sum(v['tn'] for v in ds_map.values())
    fn = sum(v['fn'] for v in ds_map.values())
    tot = sum(v['total_packets'] for v in ds_map.values())
    dec = sum(v['decoder_forward_rows_total'] for v in ds_map.values())
    e1 = sum(v['engine_exits']['exit_1'] for v in ds_map.values())
    e2 = sum(v['engine_exits']['exit_2'] for v in ds_map.values())
    e3 = sum(v['engine_exits']['exit_3'] for v in ds_map.values())
    se1 = sum(v['per_exit_scorer']['exit_1']['total_packets_all'] for v in ds_map.values())
    se2 = sum(v['per_exit_scorer']['exit_2']['total_packets_all'] for v in ds_map.values())
    m = _metrics_from_counts(tp, fp, tn, fn)
    m['total_packets'] = int(tot)
    m['decoder_forward_rows_total'] = int(dec)
    m['engine_exits'] = {'exit_1': e1, 'exit_2': e2, 'exit_3': e3}
    m['ee_engine_rate'] = float((e1 + e2) / max(1, tot))
    m['ee_scorer_rate'] = float((se1 + se2) / max(1, tot))
    return m


def _render_md(rep: dict) -> str:
    lines = [
        '# Unified V8.5.3 Canonical Suite (Option 1: V8.5.3 FP32 Primary)',
        '',
        f"- **Created (UTC):** `{rep['created_at_utc']}`",
        f"- **Entry Point:** `{rep['canonical_entry_point']}` (always injects `--early-session-alerts --preserve-unverified-source-alerts --early-probe-policy event`)",
        f"- **Hardware Host:** `{rep['hardware_host']}` | **ORT Threads:** `{rep['ort_threads']}`",
        f"- **Note:** Timing figures here are collected with `workers={rep['workers']}` for count/parity throughput; controlled sequential timing lives in `CLEAN_EE_SERFLING_BENCH.json`.",
        '',
        '## 1. Four-Dataset (4DS) Canonical Evaluation (`1,243,801` passes)',
        '',
        '| Config | Dataset | TP | FP | TN | FN | F1 | FPR | MCC | EE_engine | EE_scorer | Decoder Rows |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cfg_name, ds_info in rep['four_ds'].items():
        for ds_name, r in ds_info['per_dataset'].items():
            lines.append(
                f"| `{cfg_name}` | `{ds_name}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
                f"| {r['f1']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} "
                f"| {r['ee_engine_rate']*100:.2f}% | {r['ee_scorer_rate']*100:.2f}% | {r['decoder_forward_rows_total']:,} |"
            )
        p = ds_info['pooled']
        lines.append(
            f"| **`{cfg_name}`** | **POOLED** | **{p['tp']:,}** | **{p['fp']:,}** | **{p['tn']:,}** | **{p['fn']:,}** "
            f"| **{p['f1']*100:.3f}%** | **{p['fpr']*100:.3f}%** | **{p['mcc']:.4f}** "
            f"| **{p['ee_engine_rate']*100:.2f}%** | **{p['ee_scorer_rate']*100:.2f}%** | **{p['decoder_forward_rows_total']:,}** |"
        )
    lines += [
        '',
        '## 2. `t4_blind_8h` (`1,237,447` packets — non-blind for V8.5.3, post-hoc)',
        '',
        '| Config | TP | FP | TN | FN | F1 | FPR | MCC | MacRec(8) | Exit-1 FPR | Exit-2 FPR | Exit-3 FPR | Decoder Rows |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cfg_name, r in rep['t4_blind_8h']['configs'].items():
        pe = r['per_exit_scorer']
        lines.append(
            f"| `{cfg_name}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
            f"| {r['f1']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} | {r['macro_recall_by_attack']*100:.2f}% "
            f"| {pe['exit_1']['fpr']*100:.3f}% | {pe['exit_2']['fpr']*100:.2f}% | {pe['exit_3']['fpr']*100:.2f}% "
            f"| {r['decoder_forward_rows_total']:,} |"
        )
    lines += [
        '',
        f"- **V8.5.3 FP32 vs No-EEFP Disagreement:** `{rep['t4_blind_8h']['v853_fp32_eefp_disagreement']}`",
        '',
        '## 3. Pre-Locked Blind LAN Suites for `V8.5.3` (`Exp 1.1b`, `Exp 1.2b`, `Exp 1.3`)',
        '',
        '| Suite | Config | TP | FP | TN | FN | F1 | FPR | MCC | Exit-1 FPR | Exit-2 FPR | Exit-3 FPR | AT Updates |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for suite_key in ('exp_1_1b', 'exp_1_2b', 'exp_1_3'):
        for cfg_name, r in rep['lan_blind_suites'][suite_key]['configs'].items():
            pe = r['per_exit_scorer']
            lines.append(
                f"| `{suite_key}` | `{cfg_name}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
                f"| {r['f1']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} "
                f"| {pe['exit_1']['fpr']*100:.3f}% | {pe['exit_2']['fpr']*100:.2f}% | {pe['exit_3']['fpr']*100:.2f}% "
                f"| {r['reference_updates']} |"
            )
    e13_fp = rep['lan_blind_suites']['exp_1_3']['configs']['v853_fp32']
    if 'quiet_benign' in e13_fp and 'burst_benign' in e13_fp:
        q0, b0 = e13_fp['quiet_benign'], e13_fp['burst_benign']
        lines += [
            '',
            '### Exp 1.3 Quiet vs Burst FPR (`V8.5.3 FP32` = `Q8_0`)',
            f"- **Exact `attack_log.csv` (`tol = 0.0s`):** quiet `{q0['fp']:,}/{q0['total']:,}` (`{q0['fpr']*100:.3f}%`), burst `{b0['fp']:,}/{b0['total']:,}` (`{b0['fpr']*100:.3f}%`).",
        ]
        if 'quiet_benign_tol_1_5s' in e13_fp and 'burst_benign_tol_1_5s' in e13_fp:
            q1, b1 = e13_fp['quiet_benign_tol_1_5s'], e13_fp['burst_benign_tol_1_5s']
            lines.append(f"- **Expanded (`tol = ±1.5s`):** quiet `{q1['fp']:,}/{q1['total']:,}` (`{q1['fpr']*100:.3f}%`), burst `{b1['fp']:,}/{b1['total']:,}` (`{b1['fpr']*100:.3f}%`).")
    lines.append('')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--score-existing', action='store_true', help='Score already-completed runs in out/_tmp_runs without re-running')
    p.add_argument('--rescore-exp13', action='store_true', help='Rescore preserved exp13_fp32/exp13_q8_0 in out/ and update V853_UNIFIED_SUITE.{json,md}')
    args = p.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.rescore_exp13:
        json_path = out / 'V853_UNIFIED_SUITE.json'
        md_path = out / 'V853_UNIFIED_SUITE.md'
        rep = json.loads(json_path.read_text(encoding='utf-8'))
        sp = _load_exp_spec('exp_1_3_locked', T2_ROOT / 'exp_1_3_run_logs' / 'exp_1_3_wlan0.pcap', T2_ROOT / 'exp_1_3_run_logs' / 'attack_log.csv')
        cfgs_res = {}
        for cfg_name, sub in [('v853_fp32', 'exp13_fp32'), ('v853_q8_0', 'exp13_q8_0')]:
            rd = out / sub
            summ = json.loads((rd / 'summary.json').read_text(encoding='utf-8'))
            wall = float(summ.get('processing_seconds', 0.0))
            res, _, _ = _score_predictions(
                rd / 'predictions.csv', sp['y_true'],
                pkt_tids=sp['pkt_tids'], attack_table=sp['attack_table'],
                attack_windows=sp['attack_windows'],
            )
            cfgs_res[cfg_name] = _enrich_engine_stats(res, summ, wall)
        rep['lan_blind_suites']['exp_1_3']['configs'] = cfgs_res
        rep['created_at_utc'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        json_path.write_text(json.dumps(rep, indent=2), encoding='utf-8')
        md_path.write_text(_render_md(rep), encoding='utf-8')
        for cn, r in cfgs_res.items():
            q0, b0 = r['quiet_benign'], r['burst_benign']
            q1, b1 = r['quiet_benign_tol_1_5s'], r['burst_benign_tol_1_5s']
            print(f'[RESCORE EXP13] {cn}: tol=0s quiet={q0["fp"]}/{q0["total"]} ({q0["fpr"]*100:.3f}%) burst={b0["fp"]}/{b0["total"]} ({b0["fpr"]*100:.3f}%) | '
                  f'±1.5s quiet={q1["fp"]}/{q1["total"]} ({q1["fpr"]*100:.3f}%) burst={b1["fp"]}/{b1["total"]} ({b1["fpr"]*100:.3f}%)')
        return
    tmp_root = out / '_tmp_runs'
    tmp_root.mkdir(parents=True, exist_ok=True)
    no_freeze = out / '_no_freeze_marker.json'

    t_start = time.perf_counter()
    now_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    # Canonical flag definitions
    V853_COMMON = ['--conformal-eefp', '--adaptive-behavior', '--at-v2', '--max-packets', '512', '--max-buffer-seconds', '10.0']
    V852_COMMON = ['--conformal-eefp', '--adaptive-behavior', '--max-packets', '1000', '--max-buffer-seconds', '30.0']

    four_ds_cfgs = {
        'v853_fp32': ['--precision', 'fp32', *V853_COMMON],
        'v853_q8_0': ['--precision', 'int8_ptq_mixed', *V853_COMMON],
        'v852_t3_fp32_canonical': ['--precision', 'fp32', *V852_COMMON],
        'v852_t3_q8_0_canonical': ['--precision', 'int8_ptq_mixed', *V852_COMMON],
    }
    t4_cfgs = {
        'v853_fp32': ['--precision', 'fp32', '--continuous-stream', *V853_COMMON],
        'v853_q8_0': ['--precision', 'int8_ptq_mixed', '--continuous-stream', *V853_COMMON],
        'v853_fp32_no_at': ['--precision', 'fp32', '--continuous-stream', '--fixed', *V853_COMMON],
        'v853_fp32_no_eefp': ['--precision', 'fp32', '--continuous-stream', '--disable-eefp', *V853_COMMON],
        'v853_fp32_no_early_exit': ['--precision', 'fp32', '--continuous-stream', '--disable-early-exit', *V853_COMMON],
    }
    lan_cfgs = {
        'v853_fp32': ['--precision', 'fp32', '--continuous-stream', *V853_COMMON],
        'v853_q8_0': ['--precision', 'int8_ptq_mixed', '--continuous-stream', *V853_COMMON],
    }

    specs_4ds = load_4ds_specs()
    t4_spec = _load_t4_blind_8h_spec()
    exp_specs = {
        'exp_1_1b': _load_exp_spec('exp_1_1b_lan_benign_blind_locked', T2_ROOT / 'exp_1_1b_1_2b_pcaps' / 'lan_benign_blind_v2.pcap'),
        'exp_1_2b': _load_exp_spec('exp_1_2b_interleaved_blind_locked', T2_ROOT / 'exp_1_1b_1_2b_pcaps' / 'interleaved_blind_v2.pcap'),
        'exp_1_3': _load_exp_spec('exp_1_3_locked', T2_ROOT / 'exp_1_3_run_logs' / 'exp_1_3_wlan0.pcap', T2_ROOT / 'exp_1_3_run_logs' / 'attack_log.csv'),
    }

    # Queue all independent jobs
    jobs = []
    for cfg_name, flags in four_ds_cfgs.items():
        for sp in specs_4ds:
            jobs.append(('4ds', cfg_name, sp['name'], sp['pcaps'], flags, tmp_root / f'4ds_{cfg_name}_{sp["name"]}', False))
    for cfg_name, flags in t4_cfgs.items():
        jobs.append(('t4', cfg_name, 't4_blind_8h', t4_spec['pcaps'], flags, tmp_root / f't4_{cfg_name}', False))
    for sk, sp in exp_specs.items():
        for cfg_name, flags in lan_cfgs.items():
            keep_dir = (out / f'exp13_{"fp32" if "fp32" in cfg_name else "q8_0"}') if sk == 'exp_1_3' else (tmp_root / f'{sk}_{cfg_name}')
            jobs.append(('lan', cfg_name, sk, sp['pcaps'], flags, keep_dir, sk == 'exp_1_3'))

    raw_results = {}
    if args.score_existing:
        print(f'[UNIFIED SUITE] Scoring {len(jobs)} existing completed runs (no re-run)...', flush=True)
        for kind, cfg_name, ds_name, pcaps, flags, job_dir, keep in jobs:
            summ = json.loads((job_dir / 'summary.json').read_text(encoding='utf-8'))
            wall = float(summ.get('processing_seconds', 0.0))
            raw_results[(kind, cfg_name, ds_name)] = (summ, wall, job_dir, keep)
    else:
        print(f'[UNIFIED SUITE] Running {len(jobs)} canonical run_v8_edge.py jobs (workers={args.workers})...', flush=True)

        def _exec(job):
            kind, cfg_name, ds_name, pcaps, flags, job_dir, keep = job
            summ, wall = _run_canonical(pcaps, flags, job_dir, no_freeze)
            return kind, cfg_name, ds_name, summ, wall, job_dir, keep

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(_exec, j) for j in jobs]
            for done_i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                kind, cfg_name, ds_name, summ, wall, job_dir, keep = fut.result()
                print(f'  [{done_i:2d}/{len(jobs)}] {kind}:{ds_name}:{cfg_name} -> {wall:.1f}s (pkts={summ["packets_emitted"]:,})', flush=True)
                raw_results[(kind, cfg_name, ds_name)] = (summ, wall, job_dir, keep)

    # Score 4DS
    four_ds_out = {}
    ds_y_map = {sp['name']: (np.asarray(sp['y_u8'], dtype=np.uint8) if isinstance(sp['y_u8'], np.ndarray) else np.load(sp['y_u8'])) for sp in specs_4ds}
    for cfg_name in four_ds_cfgs:
        per_ds = {}
        for sp in specs_4ds:
            summ, wall, job_dir, _ = raw_results[('4ds', cfg_name, sp['name'])]
            res, _, _ = _score_predictions(job_dir / 'predictions.csv', ds_y_map[sp['name']])
            per_ds[sp['name']] = _enrich_engine_stats(res, summ, wall)
        four_ds_out[cfg_name] = {
            'blind_status_for_v853': 'development_comparative',
            'flags': four_ds_cfgs[cfg_name],
            'per_dataset': per_ds,
            'pooled': _pool_4ds(per_ds),
        }

    # Score t4_blind_8h + disagreement between v853_fp32 and v853_fp32_no_eefp
    t4_out = {}
    t4_preds = {}
    t4_exits = {}
    for cfg_name in t4_cfgs:
        summ, wall, job_dir, _ = raw_results[('t4', cfg_name, 't4_blind_8h')]
        res, yp, ex_arr = _score_predictions(
            job_dir / 'predictions.csv', t4_spec['y_true'],
            pkt_tids=t4_spec['pkt_tids'], attack_table=t4_spec['attack_table'],
        )
        t4_out[cfg_name] = _enrich_engine_stats(res, summ, wall)
        t4_preds[cfg_name] = yp
        t4_exits[cfg_name] = ex_arr

    ee_mask = t4_exits['v853_fp32'] < 2
    dis = int(np.sum(ee_mask & (t4_preds['v853_fp32'] != t4_preds['v853_fp32_no_eefp'])))
    ee_n = int(np.sum(ee_mask))
    t4_disagree = {
        'early_exited_packets_scorer': ee_n,
        'disagree_count': dis,
        'joint_disagreement_rate': float(dis / max(1, len(t4_spec['y_true']))),
        'conditional_disagreement_rate': float(dis / max(1, ee_n)),
    }

    # Score LAN blind suites
    lan_out = {}
    for sk, sp in exp_specs.items():
        cfgs_res = {}
        for cfg_name in lan_cfgs:
            summ, wall, job_dir, _ = raw_results[('lan', cfg_name, sk)]
            res, _, _ = _score_predictions(
                job_dir / 'predictions.csv', sp['y_true'],
                pkt_tids=sp['pkt_tids'], attack_table=sp['attack_table'],
                attack_windows=sp['attack_windows'],
            )
            cfgs_res[cfg_name] = _enrich_engine_stats(res, summ, wall)
        lan_out[sk] = {
            'blind_status_for_v853': 'pre_locked_blind_for_v853',
            'lock_created_at_utc': sp['lock_created_at_utc'],
            'total_packets': sp['packets'],
            'configs': cfgs_res,
        }

    # Clean up temporary prediction dirs (preserving exp13_fp32 & exp13_q8_0)
    shutil.rmtree(tmp_root, ignore_errors=True)

    report = {
        'schema': 'v853_unified_suite_v1',
        'created_at_utc': now_utc,
        'total_wall_seconds': round(time.perf_counter() - t_start, 2),
        'canonical_entry_point': 'V8_1_edge_int8/run_v8_edge.py',
        'canonical_injected_flags': ['--early-session-alerts', '--preserve-unverified-source-alerts', '--early-probe-policy', 'event'],
        'primary_model': 'V8.5.3 FP32 (512/10s, --conformal-eefp --adaptive-behavior --at-v2)',
        'compression_counterpart': 'V8.5.3 Q8_0 (W8A32, 64.59 KiB vs 182.33 KiB)',
        'hardware_host': f'{platform.node()} ({platform.processor()})',
        'ort_threads': 1,
        'workers': int(args.workers),
        'four_ds': four_ds_out,
        't4_blind_8h': {
            'blind_status_for_v853': 'non_blind_for_v853_post_hoc_blind_for_v852',
            'total_packets': t4_spec['packets'],
            'configs': t4_out,
            'v853_fp32_eefp_disagreement': t4_disagree,
        },
        'lan_blind_suites': lan_out,
        't3_blind_reference': _load_t3_blind_reference(),
    }
    json_path = out / 'V853_UNIFIED_SUITE.json'
    md_path = out / 'V853_UNIFIED_SUITE.md'
    json_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    md_path.write_text(_render_md(report), encoding='utf-8')
    print(f'[UNIFIED SUITE DONE] Wrote {json_path} ({report["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
