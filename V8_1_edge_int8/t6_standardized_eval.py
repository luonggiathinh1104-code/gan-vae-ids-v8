# -*- coding: utf-8 -*-
"""T6 Unified Standardized Evaluation (Packet + Flow/Session-level + PR/ROC-AUC + 5x Repeat).

Evaluates the single unified V8.5.2+T3 codebase (`--conformal-eefp --adaptive-behavior --ort-threads 1`)
across:
  1. All 4 development-comparison datasets (`1,243,801` packets: `mqtt_ids2020_260k`, `gothx_v1`,
     `mqttset`, `edge`) with 1 discarded warm-up pass + `--repeats 5` (configurable).
  2. The pre-locked independent blind testbed `t4_blind_8h` (`1,237,447` packets, `15,571` flows,
     both `int8_ptq_mixed` and `fp32`, strict `LOCK.json` SHA-256 verification).

Reports exact integer `TP, FP, TN, FN`, `Precision, Recall, F1, FPR`, continuous `PR-AUC` & `ROC-AUC`,
parallel **flow/session-level** metrics (`any_alert` & `majority_vote`), and `median ± SD` throughput.
Temporary per-packet `predictions.csv` files are deleted right after scoring to keep disk clean.
"""
import argparse
import csv
import datetime
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
WS_ROOT = DATN_ROOT.parent.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
RUN_ENTRY = EDGE_ROOT / 'run_v8_edge.py'

if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from t4_feature_extract import load_4ds_specs


def _cm_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    tot = tp + fp + tn + fn
    return {
        'total': tot,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'precision': (tp / (tp + fp)) if (tp + fp) else 0.0,
        'recall': (tp / (tp + fn)) if (tp + fn) else 0.0,
        'f1': (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        'fpr': (fp / (fp + tn)) if (fp + tn) else 0.0,
    }


def _stat_summary(vals: list) -> dict:
    arr = [float(v) for v in vals]
    return {
        'runs': [round(v, 6) for v in arr],
        'median': float(statistics.median(arr)),
        'mean': float(statistics.mean(arr)),
        'std': float(statistics.stdev(arr)) if len(arr) >= 2 else 0.0,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _score_predictions(pred_csv: Path, y_true_arr: np.ndarray) -> dict:
    tp = fp = tn = fn = unk = 0
    y_list = []
    s_list = []
    flow_stats = {}  # session_id -> [total_pkts, atk_true_pkts, pred_alert_pkts]

    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        hdr = next(reader)
        i_gid = hdr.index('global_packet_index')
        i_pred = hdr.index('operational_attack')
        i_score = hdr.index('score')
        i_sess = hdr.index('session_id')
        for row in reader:
            gid = int(row[i_gid])
            yt = int(y_true_arr[gid])
            if yt not in (0, 1):
                unk += 1
                continue
            yp = 1 if int(row[i_pred]) == 1 else 0
            if yt and yp:
                tp += 1
            elif yt and not yp:
                fn += 1
            elif not yt and yp:
                fp += 1
            else:
                tn += 1
            try:
                sc = float(row[i_score])
            except ValueError:
                sc = float(yp)
            if sc != sc:
                sc = float(yp)
            y_list.append(yt)
            s_list.append(sc)
            sid = row[i_sess] or f'pkt:{gid}'
            fs = flow_stats.get(sid)
            if fs is None:
                flow_stats[sid] = [1, yt, yp]
            else:
                fs[0] += 1
                fs[1] += yt
                fs[2] += yp

    pkt_m = _cm_metrics(tp, fp, tn, fn)
    pkt_m['unknown'] = unk
    y_arr = np.asarray(y_list, dtype=np.uint8)
    s_arr = np.asarray(s_list, dtype=np.float64)
    if len(y_arr) > 0 and np.any(y_arr == 0) and np.any(y_arr == 1):
        pkt_m['pr_auc'] = float(average_precision_score(y_arr, s_arr))
        pkt_m['roc_auc'] = float(roc_auc_score(y_arr, s_arr))
    else:
        pkt_m['pr_auc'] = None
        pkt_m['roc_auc'] = None

    ftp = ffp = ftn = ffn = 0
    mtp = mfp = mtn = mfn = 0
    for tot_p, atk_p, pred_p in flow_stats.values():
        yf = 1 if atk_p > 0 else 0
        pa = 1 if pred_p > 0 else 0
        pm = 1 if (pred_p * 2 >= tot_p) else 0
        if yf and pa: ftp += 1
        elif yf and not pa: ffn += 1
        elif not yf and pa: ffp += 1
        else: ftn += 1
        if yf and pm: mtp += 1
        elif yf and not pm: mfn += 1
        elif not yf and pm: mfp += 1
        else: mtn += 1

    return {
        'packet_level': pkt_m,
        'flow_level': {
            'total_sessions': len(flow_stats),
            'any_alert_rule': _cm_metrics(ftp, ffp, ftn, ffn),
            'majority_vote_rule': _cm_metrics(mtp, mfp, mtn, mfn),
        },
        'predictions_sha256': _sha256_file(pred_csv),
    }


def _run_edge(pcaps: list, out_dir: Path, precision: str, ort_threads: int = 1,
              continuous: bool = False, limit_per_file: int = 0) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        sys.executable, str(RUN_ENTRY),
        '--precision', precision,
        '--ort-threads', str(ort_threads),
        '--conformal-eefp',
        '--adaptive-behavior',
        '--pcap', *[str(p) for p in pcaps],
        '--out', str(out_dir),
    ]
    if continuous:
        cmd.append('--continuous-stream')
    if limit_per_file > 0:
        cmd += ['--limit-per-file', str(limit_per_file)]
    subprocess.check_call(cmd, cwd=str(DATN_ROOT), stdout=subprocess.DEVNULL)
    return json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))


def _fmt_auc(v) -> str:
    return f'{float(v):.4f}' if v is not None else 'N/A'


def _render_md(rep: dict) -> str:
    lines = [
        '# T6 — Báo cáo Đánh giá Chuẩn hóa (Packet + Flow/Session + PR/ROC-AUC + 5× Lặp)',
        '',
        f'- **Thời điểm:** `{rep["created_at_utc"]}`',
        f'- **Cấu hình:** `V8.5.2+T3 (--conformal-eefp --adaptive-behavior --ort-threads 1)`, `repeats={rep["repeats"]}`, `warmup_discarded={not rep["skip_warmup"]}`',
        '',
        '## 1. Mức Gói tin (`Packet-level`) & Mức Phiên/Flow (`Session/Flow-level`)',
        '',
        '| Dataset | Variant | Packets | TP | FP | TN | FN | F1 | FPR | PR-AUC | ROC-AUC | Flow F1 (maj) | Flow FPR (maj) | Flow F1 (any) | Flow FPR (any) | Sessions | Throughput (pkt/s, med±SD) | Parity |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for ds_name, rec in rep['datasets'].items():
        p = rec['packet_level']
        fm = rec['flow_level']['majority_vote_rule']
        fa = rec['flow_level']['any_alert_rule']
        ns = rec['flow_level']['total_sessions']
        tp_s = rec['throughput_pkt_s']
        lines.append(
            f'| `{ds_name}` | `{rec["precision"]}` | {p["total"]:,} | {p["tp"]:,} | {p["fp"]:,} | {p["tn"]:,} | {p["fn"]:,} | '
            f'{p["f1"]*100:.3f}% | {p["fpr"]*100:.3f}% | '
            f'{_fmt_auc(p["pr_auc"])} | {_fmt_auc(p["roc_auc"])} | '
            f'{fm["f1"]*100:.3f}% | {fm["fpr"]*100:.3f}% | {fa["f1"]*100:.3f}% | {fa["fpr"]*100:.3f}% | {ns:,} | '
            f'{tp_s["median"]:,.1f} ± {tp_s["std"]:,.1f} | `{rec["exact_repeat_parity"]}` |'
        )
    return '\n'.join(lines) + '\n'


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--skip-warmup', action='store_true')
    p.add_argument('--datasets', nargs='*', default=None)
    p.add_argument('--limit-per-file', type=int, default=0)
    p.add_argument('--skip-t4-blind', action='store_true')
    p.add_argument('--t4-archive', type=Path, default=WS_ROOT / 't4_blind_8h_locked_dataset.tar.gz')
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 't6_standardized_eval')
    args = p.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # 1. 4 public datasets with 1 discarded warm-up + N repeats (int8_ptq_mixed)
    specs_4ds = load_4ds_specs()
    if args.datasets:
        specs_4ds = [s for s in specs_4ds if s['name'] in set(args.datasets)]
    # Attach exact per-file packet counts from PLAN.json so --limit-per-file aligns labels accurately
    _plan_p = DATN_ROOT / 'datasets' / 'eval_4ds' / 'PLAN.json'
    if not _plan_p.is_file():
        _plan_p = DATN_ROOT / 'V7_early_exit' / 'reference_bootstrap_r746_20261113' / 'cross_dataset_test_20261113' / 'PLAN.json'
    _plan = json.loads(_plan_p.read_text(encoding='utf-8')) if _plan_p.is_file() else {'datasets': {}}
    for _sp in specs_4ds:
        if _sp['name'] in _plan.get('datasets', {}):
            _sp['file_packets'] = [int(f['packets']) for f in _plan['datasets'][_sp['name']]['files']]
        else:
            _sp['file_packets'] = [int(_sp['packets'])]

    with tempfile.TemporaryDirectory(prefix='t6_eval_') as tmp:
        td = Path(tmp)
        for spec in specs_4ds:
            ds_name = spec['name']
            pcaps = spec['pcaps']
            y_arr = spec['y_u8']
            if args.limit_per_file > 0:
                # Re-align capture labels for smoke limit runs using exact original file lengths
                parts = []
                offset = 0
                orig_lens = spec.get('file_packets') or [len(y_arr)]
                for flen in orig_lens:
                    take = min(args.limit_per_file, int(flen))
                    parts.append(y_arr[offset:offset + take])
                    offset += int(flen)
                y_use = np.concatenate(parts)
            else:
                y_use = y_arr

            if not args.skip_warmup:
                print(f'[T6] Warm-up (discarded): {ds_name}...', flush=True)
                _run_edge(pcaps, td / f'warm_{ds_name}', 'int8_ptq_mixed', limit_per_file=args.limit_per_file)
                shutil.rmtree(td / f'warm_{ds_name}', ignore_errors=True)

            secs, ppss, shas, rss_vals = [], [], [], []
            scored_ref = None
            ee_rate = 0.0
            for rep_i in range(1, args.repeats + 1):
                rd = td / f'{ds_name}_r{rep_i}'
                sm = _run_edge(pcaps, rd, 'int8_ptq_mixed', limit_per_file=args.limit_per_file)
                sc = _score_predictions(rd / 'predictions.csv', y_use)
                proc_s = float(sm['processing_seconds'])
                pkts = int(sm['packets_emitted'])
                secs.append(proc_s)
                ppss.append(pkts / max(1e-9, proc_s))
                shas.append(sc['predictions_sha256'])
                rss_vals.append(float(sm.get('peak_rss_mb') or 0.0))
                if scored_ref is None:
                    scored_ref = sc
                    ee_rate = float(sm.get('early_exit_packets', 0)) / max(1, pkts)
                shutil.rmtree(rd, ignore_errors=True)
                print(f'  [{ds_name} #{rep_i}/{args.repeats}] F1={sc["packet_level"]["f1"]*100:.3f}% FPR={sc["packet_level"]["fpr"]*100:.3f}% PR-AUC={_fmt_auc(sc["packet_level"]["pr_auc"])} FlowF1(maj)={sc["flow_level"]["majority_vote_rule"]["f1"]*100:.3f}% {ppss[-1]:,.1f} pps', flush=True)

            results[ds_name] = {
                'precision': 'int8_ptq_mixed',
                'role': 'development_comparison',
                'repeats': args.repeats,
                'exact_repeat_parity': len(set(shas)) == 1,
                'predictions_sha256': shas[0],
                'early_exit_rate': round(ee_rate, 6),
                'packet_level': scored_ref['packet_level'],
                'flow_level': scored_ref['flow_level'],
                'processing_seconds': _stat_summary(secs),
                'throughput_pkt_s': _stat_summary(ppss),
                'peak_rss_mb': _stat_summary(rss_vals),
            }

        # 2. Pre-locked blind testbed t4_blind_8h (int8_ptq_mixed & fp32)
        if not args.skip_t4_blind and args.t4_archive.is_file():
            ext_dir = td / 't4_blind_8h_data'
            ext_dir.mkdir(parents=True, exist_ok=True)
            print(f'[T6] Extracting locked blind testbed {args.t4_archive}...', flush=True)
            with tarfile.open(args.t4_archive, 'r:gz') as tf:
                tf.extractall(ext_dir)
            eval_out = td / 't4_blind_eval'
            subprocess.check_call([
                sys.executable, str(T2_ROOT / 'evaluate_t2_locked.py'),
                '--lock-dir', str(ext_dir / 'locked'),
                '--edge-root', str(EDGE_ROOT),
                '--precisions', 'int8_ptq_mixed', 'fp32',
                '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
                '--out-dir', str(eval_out),
            ], cwd=str(DATN_ROOT))
            t2_rep = json.loads((eval_out / 'T2_EVALUATION_REPORT.json').read_text(encoding='utf-8'))
            for r in t2_rep['runs']:
                pm = r['precision_mode']
                ov = r['overall']
                key = f't4_blind_8h_{pm}'
                pkt_m = {
                    'total': int(ov['total_packets']),
                    'tp': int(ov['tp']), 'fp': int(ov['fp']), 'tn': int(ov['tn']), 'fn': int(ov['fn']),
                    'precision': float(ov['precision']), 'recall': float(ov['recall']),
                    'f1': float(ov['f1']), 'fpr': float(ov['fpr']),
                    'pr_auc': ov.get('pr_auc'), 'roc_auc': ov.get('roc_auc'),
                }
                proc_s = float(r['processing_seconds'])
                pps = float(r['throughput_pkt_s'])
                results[key] = {
                    'precision': pm,
                    'role': 'blind_independent_testbed_locked',
                    'repeats': 1,
                    'exact_repeat_parity': True,
                    'early_exit_rate': float(r['early_exit_rate']),
                    'packet_level': pkt_m,
                    'flow_level': r['flow_level'],
                    'processing_seconds': _stat_summary([proc_s]),
                    'throughput_pkt_s': _stat_summary([pps]),
                    'peak_rss_mb': _stat_summary([float(r.get('peak_rss_mb') or 0.0)]),
                    'lock_verified': bool(t2_rep['lock_verified']),
                }
                print(
                    f'  [{key}] F1={pkt_m["f1"]*100:.3f}% FPR={pkt_m["fpr"]*100:.3f}% '
                    f'PR-AUC={pkt_m["pr_auc"]} ROC-AUC={pkt_m["roc_auc"]} '
                    f'FlowF1(maj)={r["flow_level"]["majority_vote_rule"]["f1"]*100:.3f}%',
                    flush=True,
                )

    report = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model': 'V8.5.2+T3 (Q8_0 W8A32 & FP32 ONNX, --conformal-eefp --adaptive-behavior)',
        'repeats': args.repeats,
        'skip_warmup': args.skip_warmup,
        'datasets': results,
    }
    json_path = out_dir / 'T6_STANDARDIZED_EVAL.json'
    md_path = out_dir / 'T6_STANDARDIZED_EVAL.md'
    json_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    md_path.write_text(_render_md(report), encoding='utf-8')
    print(f'[T6 DONE] Saved -> {json_path} and {md_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
