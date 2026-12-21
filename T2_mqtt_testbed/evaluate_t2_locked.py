# -*- coding: utf-8 -*-
"""T2 Pre-Locked Blind Evaluation & Exact Scoring Runner for V8.1 Edge (Torch-free).

1. Strictly verifies every SHA-256 digest in LOCK.json (PCAPs + label artifacts)
   before running any model inference.
2. Runs V8.1 Edge ONNX inference (--precision int8_ptq_mixed / fp32, --ort-threads 1)
   over all locked PCAPs in exact LOCK.json order (benign hours -> attack_mix).
3. Streams predictions.csv row-by-row (low RAM for RPi4) against packet_labels.u8
   and attack_log.csv to compute exact integer confusion matrices (TP, FP, TN, FN),
   14h benign hourly FPR stability, 8-attack per-type Recall, Early-Exit rates,
   throughput, and Peak RSS.
"""
import argparse
import csv
import datetime
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def empty_cm() -> dict:
    return {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}


def add_cm(cm: dict, y_true: int, y_pred: int) -> None:
    if y_true == 1:
        if y_pred == 1:
            cm['tp'] += 1
        else:
            cm['fn'] += 1
    else:
        if y_pred == 1:
            cm['fp'] += 1
        else:
            cm['tn'] += 1


def finalize_metrics(cm: dict) -> dict:
    tp, fp, tn, fn = cm['tp'], cm['fp'], cm['tn'], cm['fn']
    total = tp + fp + tn + fn
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else None
    acc = ((tp + tn) / total) if total > 0 else None
    return {
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
        'total_packets': total,
        'precision': round(prec, 6) if prec is not None else None,
        'recall': round(rec, 6) if rec is not None else None,
        'f1': round(f1, 6) if f1 is not None else None,
        'fpr': round(fpr, 6) if fpr is not None else None,
        'accuracy': round(acc, 6) if acc is not None else None,
    }


def fmt_pct(val) -> str:
    return 'N/A' if val is None else f'{val * 100.0:.3f}%'


def load_attack_events(csv_path: Path) -> list:
    events = []
    if csv_path is None or not csv_path.is_file():
        return events
    with csv_path.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            events.append({
                'attack_id': int(row['attack_id']),
                'attack_type': row['attack_type'].strip(),
                'start_epoch': float(row['start_epoch']),
                'end_epoch': float(row['end_epoch']),
            })
    return events


def find_attack_type(ts: float, events: list, tol: float) -> str:
    for ev in events:
        if ev['start_epoch'] - tol <= ts <= ev['end_epoch'] + tol:
            return ev['attack_type']
    return 'unmatched_attack'


def _resolve_locked_pcap(lock_dir: Path, entry: dict) -> Path:
    raw = Path(entry['file'])
    if raw.is_file():
        return raw
    name = entry.get('name') or raw.name
    for cand in (
        lock_dir.parent / 'pcaps' / 'benign' / name,
        lock_dir.parent / 'pcaps' / name,
        lock_dir / name,
    ):
        if cand.is_file():
            return cand
    return raw


def resolve_attack_log(lock_dir: Path, lock_doc: dict, explicit: Path) -> Path:
    if explicit is not None:
        return explicit
    candidates = [lock_dir / 'attack_log.csv', lock_dir.parent / 'pcaps' / 'attack_log.csv']
    for item in lock_doc.get('inputs_pcaps', []):
        if item.get('role') == 'attack_mix':
            candidates.append(Path(item['file']).parent / 'attack_log.csv')
    for c in candidates:
        if c.is_file():
            return c
    return None


def verify_lock(lock_dir: Path, attack_log_path: Path) -> dict:
    lock_path = lock_dir / 'LOCK.json'
    if not lock_path.is_file():
        raise SystemExit(f'[LOCK FAIL] Missing {lock_path}')
    lock_doc = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock_doc.get('locked_before_first_model_run') is not True:
        raise SystemExit('[LOCK FAIL] LOCK.json does not have locked_before_first_model_run == true')

    resolved_log = resolve_attack_log(lock_dir, lock_doc, attack_log_path)

    for entry in lock_doc.get('inputs_pcaps', []):
        p = _resolve_locked_pcap(lock_dir, entry)
        if not p.is_file():
            raise SystemExit(f'[LOCK FAIL] Missing locked PCAP: {p}')
        actual = sha256_file(p)
        if actual != entry['sha256']:
            raise SystemExit(
                f'[LOCK FAIL] SHA-256 mismatch for PCAP {p.name}: expected {entry["sha256"]}, got {actual}'
            )
        entry['file'] = str(p)

    artifacts = lock_doc.get('artifacts', {})
    for name in ('flow_labels.csv', 'packet_labels.u8', 'sample_50_flows_audit.csv'):
        expected = artifacts.get(name)
        if not expected:
            raise SystemExit(f'[LOCK FAIL] Missing digest for artifact {name} in LOCK.json')
        ap = lock_dir / name
        if not ap.is_file():
            raise SystemExit(f'[LOCK FAIL] Missing artifact file: {ap}')
        actual = sha256_file(ap)
        if actual != expected:
            raise SystemExit(
                f'[LOCK FAIL] SHA-256 mismatch for {name}: expected {expected}, got {actual}'
            )

    expected_tid_sha = artifacts.get('packet_type_ids.u8')
    if expected_tid_sha:
        tid_path = lock_dir / 'packet_type_ids.u8'
        if not tid_path.is_file():
            raise SystemExit(f'[LOCK FAIL] Missing artifact file: {tid_path}')
        actual_tid_sha = sha256_file(tid_path)
        if actual_tid_sha != expected_tid_sha:
            raise SystemExit(
                f'[LOCK FAIL] SHA-256 mismatch for packet_type_ids.u8: expected {expected_tid_sha}, got {actual_tid_sha}'
            )
        tid_len = tid_path.stat().st_size
        if tid_len != int(lock_doc['total_packets']):
            raise SystemExit(
                f'[LOCK FAIL] packet_type_ids.u8 length ({tid_len}) != total_packets ({lock_doc["total_packets"]})'
            )

    expected_log_sha = artifacts.get('attack_log.csv')
    if expected_log_sha:
        if resolved_log is None or not resolved_log.is_file():
            raise SystemExit('[LOCK FAIL] LOCK.json requires attack_log.csv, but file was not found (pass --attack-log)')
        actual_log_sha = sha256_file(resolved_log)
        if actual_log_sha != expected_log_sha:
            raise SystemExit(
                f'[LOCK FAIL] SHA-256 mismatch for {resolved_log}: expected {expected_log_sha}, got {actual_log_sha}'
            )

    u8_len = (lock_dir / 'packet_labels.u8').stat().st_size
    if u8_len != int(lock_doc['total_packets']):
        raise SystemExit(
            f'[LOCK FAIL] packet_labels.u8 length ({u8_len}) != total_packets ({lock_doc["total_packets"]})'
        )

    lock_doc['_resolved_attack_log'] = str(resolved_log) if resolved_log is not None else None
    print(
        f'[LOCK OK] Verified {len(lock_doc["inputs_pcaps"])} PCAPs + all label artifacts '
        f'({lock_doc["total_packets"]:,} packets)',
        flush=True,
    )
    return lock_doc


def score_prediction_run(
    run_out: Path,
    lock_doc: dict,
    pkt_labels: bytes,
    events: list,
    tol: float,
    pkt_type_ids: bytes = None,
    attack_type_table: list = None,
) -> dict:
    pred_csv = run_out / 'predictions.csv'
    summary_path = run_out / 'summary.json'
    if not pred_csv.is_file() or not summary_path.is_file():
        raise SystemExit(f'[EVAL FAIL] Missing predictions.csv or summary.json in {run_out}')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if not summary.get('completed'):
        raise SystemExit(f'[EVAL FAIL] Run in {run_out} is not marked completed=true')

    inputs = lock_doc['inputs_pcaps']
    n_files = len(inputs)
    expected_total = len(pkt_labels)

    cm_all = empty_cm()
    cm_src_all = empty_cm()
    cm_benign_phase = empty_cm()
    cm_attack_mix_phase = empty_cm()
    per_file_cm = [empty_cm() for _ in range(n_files)]
    per_attack_cm = {}
    for ev in events:
        per_attack_cm.setdefault(ev['attack_type'], empty_cm())

    # Collect continuous scores for exact PR-AUC / ROC-AUC and per-session flow-level metrics
    y_true_list = []
    score_list = []
    flow_stats = {}  # session_id -> [total_pkts, atk_true_pkts, pred_alert_pkts]

    row_count = 0
    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        idx_pkt = header.index('global_packet_index')
        idx_file = header.index('input_file_index')
        idx_ts = header.index('epoch_time')
        idx_src = header.index('source_attack')
        idx_pred = header.index('operational_attack')
        idx_score = header.index('score') if 'score' in header else -1
        idx_sess = header.index('session_id') if 'session_id' in header else -1

        for row in reader:
            g_idx = int(row[idx_pkt])
            if g_idx != row_count:
                raise SystemExit(f'[EVAL FAIL] Packet index out of order at row {row_count}: got {g_idx}')
            if g_idx >= expected_total:
                raise SystemExit(f'[EVAL FAIL] predictions.csv exceeds locked packet count {expected_total}')

            y_true = pkt_labels[g_idx]
            y_pred = 1 if int(row[idx_pred]) == 1 else 0
            y_src = int(row[idx_src])
            f_idx = int(row[idx_file])
            ts = float(row[idx_ts])

            add_cm(cm_all, y_true, y_pred)
            if y_src in (0, 1):
                add_cm(cm_src_all, y_true, y_src)

            if y_true in (0, 1) and idx_score >= 0:
                try:
                    sc = float(row[idx_score])
                except ValueError:
                    sc = float(y_pred)
                if sc != sc:  # NaN guard
                    sc = float(y_pred)
                y_true_list.append(y_true)
                score_list.append(sc)

            if y_true in (0, 1) and idx_sess >= 0:
                sid = row[idx_sess] or f'pkt:{g_idx}'
                fs = flow_stats.get(sid)
                if fs is None:
                    flow_stats[sid] = [1, 1 if y_true == 1 else 0, 1 if y_pred == 1 else 0]
                else:
                    fs[0] += 1
                    if y_true == 1:
                        fs[1] += 1
                    if y_pred == 1:
                        fs[2] += 1

            role = inputs[f_idx]['role']
            add_cm(per_file_cm[f_idx], y_true, y_pred)
            if role == 'benign':
                add_cm(cm_benign_phase, y_true, y_pred)
            else:
                add_cm(cm_attack_mix_phase, y_true, y_pred)

            if y_true == 1:
                if pkt_type_ids is not None and attack_type_table:
                    tid = pkt_type_ids[g_idx]
                    atype = attack_type_table[tid - 1] if 0 < tid <= len(attack_type_table) else (find_attack_type(ts, events, tol) if events else 'attack')
                else:
                    atype = find_attack_type(ts, events, tol) if events else 'attack'
                bucket = per_attack_cm.setdefault(atype, empty_cm())
                add_cm(bucket, 1, y_pred)

            row_count += 1

    if row_count != expected_total:
        raise SystemExit(f'[EVAL FAIL] Row count mismatch: predictions={row_count} != locked={expected_total}')

    overall_m = finalize_metrics(cm_all)
    if y_true_list and len(set(y_true_list)) == 2:
        try:
            import numpy as np
            from sklearn.metrics import average_precision_score, roc_auc_score
            y_arr = np.asarray(y_true_list, dtype=np.uint8)
            s_arr = np.asarray(score_list, dtype=np.float64)
            overall_m['pr_auc'] = round(float(average_precision_score(y_arr, s_arr)), 6)
            overall_m['roc_auc'] = round(float(roc_auc_score(y_arr, s_arr)), 6)
        except Exception:
            overall_m['pr_auc'] = None
            overall_m['roc_auc'] = None
    else:
        overall_m['pr_auc'] = None
        overall_m['roc_auc'] = None

    cm_flow_any = empty_cm()
    cm_flow_maj = empty_cm()
    for tot_p, atk_p, pred_p in flow_stats.values():
        y_f = 1 if atk_p > 0 else 0
        p_any = 1 if pred_p > 0 else 0
        p_maj = 1 if (pred_p * 2 >= tot_p) else 0
        add_cm(cm_flow_any, y_f, p_any)
        add_cm(cm_flow_maj, y_f, p_maj)
    flow_level = {
        'total_sessions': len(flow_stats),
        'any_alert_rule': finalize_metrics(cm_flow_any),
        'majority_vote_rule': finalize_metrics(cm_flow_maj),
    } if flow_stats else None

    proc_s = float(summary.get('processing_seconds') or 0.0)
    e1 = int(summary.get('v8_exit1_packets', 0))
    e2 = int(summary.get('v8_exit2_packets', 0))
    e3 = int(summary.get('v8_exit3_packets', 0))
    ee_pkts = int(summary.get('early_exit_packets', e1 + e2))
    ee_rate = (ee_pkts / row_count) if row_count > 0 else 0.0
    thr_pkt_s = (row_count / proc_s) if proc_s > 0 else 0.0

    per_file_report = []
    for f_idx, entry in enumerate(inputs):
        fm = finalize_metrics(per_file_cm[f_idx])
        fm['file_index'] = f_idx
        fm['name'] = entry['name']
        fm['role'] = entry['role']
        fm['sha256'] = entry['sha256']
        per_file_report.append(fm)

    per_attack_report = {
        atype: finalize_metrics(cm)
        for atype, cm in sorted(per_attack_cm.items())
    }

    return {
        'precision_mode': summary.get('precision'),
        'ort_threads': summary.get('ort_threads'),
        'onnx_model_bytes': summary.get('onnx_model_bytes'),
        'processing_seconds': round(proc_s, 4),
        'throughput_pkt_s': round(thr_pkt_s, 2),
        'peak_rss_mb': summary.get('peak_rss_mb'),
        'windows': summary.get('windows'),
        'warmup_windows': summary.get('warmup_windows'),
        'warmup_alerts': summary.get('warmup_alerts'),
        'reference_updates': summary.get('reference_updates'),
        'rollbacks': summary.get('rollbacks'),
        'v8_exit1_packets': e1,
        'v8_exit2_packets': e2,
        'v8_exit3_packets': e3,
        'early_exit_packets': ee_pkts,
        'early_exit_rate': round(ee_rate, 6),
        'overall': overall_m,
        'flow_level': flow_level,
        'source_baseline_within_run': finalize_metrics(cm_src_all),
        'benign_phase': finalize_metrics(cm_benign_phase),
        'attack_mix_phase': finalize_metrics(cm_attack_mix_phase),
        'per_file': per_file_report,
        'per_attack_type': per_attack_report,
        'out_dir': str(run_out),
    }


def render_markdown(report: dict) -> str:
    lines = [
        '# Báo cáo Đánh giá Mù T2 (Pre-Locked Testbed)',
        '',
        f'- **Thời điểm:** `{report["evaluated_at_utc"]}`',
        f'- **LOCK.json đã xác thực:** `{report["lock_verified"]}` (`{report["total_packets"]:,}` gói, `{report["total_flows"]:,}` flows)',
        f'- **Lệnh cấu hình:** `ort_threads={report["ort_threads"]}`, `realtime_profile={report["realtime_profile"]}`, `adaptive_behavior={report.get("adaptive_behavior", False)}`, `continuous_stream={report.get("continuous_stream", False)}`',
        '',
        '## 1. Tổng hợp Toàn tập T2 (Cùng codebase ONNX)',
        '',
        '| Biến thể | ONNX Bytes | Tổng gói | TP | FP | TN | FN | Precision | Recall | F1 | FPR | EE% | Thời gian (s) | Tốc độ (pkt/s) | Peak RSS (MB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in report['runs']:
        o = r['overall']
        lines.append(
            f'| `{r["precision_mode"]}` | {r["onnx_model_bytes"]} | {o["total_packets"]:,} | '
            f'{o["tp"]:,} | {o["fp"]:,} | {o["tn"]:,} | {o["fn"]:,} | '
            f'{fmt_pct(o["precision"])} | {fmt_pct(o["recall"])} | {fmt_pct(o["f1"])} | {fmt_pct(o["fpr"])} | '
            f'{fmt_pct(r["early_exit_rate"])} | {r["processing_seconds"]:.2f} | {r["throughput_pkt_s"]:.2f} | {r["peak_rss_mb"]} |'
        )

    if len(report['runs']) >= 2:
        base = report['runs'][0]
        lines += ['', '## 2. Đối chứng Pha Benign nền & Pha Tấn công hỗn hợp', '']
    else:
        lines += ['', '## 2. Chi tiết Pha Benign nền & Pha Tấn công hỗn hợp', '']

    lines += [
        '| Biến thể | Benign Phase FPR (FP / TN+FP) | Attack-Mix Recall | Attack-Mix FPR | Warmup Windows | Ref Updates | Rollbacks |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in report['runs']:
        bp = r['benign_phase']
        ap = r['attack_mix_phase']
        lines.append(
            f'| `{r["precision_mode"]}` | {fmt_pct(bp["fpr"])} ({bp["fp"]:,} / {bp["total_packets"]:,}) | '
            f'{fmt_pct(ap["recall"])} | {fmt_pct(ap["fpr"])} | {r["warmup_windows"]} | {r["reference_updates"]} | {r["rollbacks"]} |'
        )

    lines += ['', '## 3. Recall theo từng kịch bản trong 8 loại tấn công', '']
    atk_names = sorted({k for r in report['runs'] for k in r['per_attack_type']})
    hdr = '| Kịch bản | ' + ' | '.join(f'`{r["precision_mode"]}` Recall (TP / TP+FN)' for r in report['runs']) + ' |'
    sep = '|---|' + '|'.join('---:' for _ in report['runs']) + '|'
    lines += [hdr, sep]
    for aname in atk_names:
        cells = []
        for r in report['runs']:
            m = r['per_attack_type'].get(aname)
            if m is None:
                cells.append('N/A')
            else:
                cells.append(f'{fmt_pct(m["recall"])} ({m["tp"]:,} / {m["tp"] + m["fn"]:,})')
        lines.append(f'| `{aname}` | ' + ' | '.join(cells) + ' |')

    lines += ['', '## 4. Ổn định FPR theo từng file/giờ Benign', '']
    first = report['runs'][0]
    lines.append(f'*(Hiển thị cho `{first["precision_mode"]}`)*')
    lines += [
        '',
        '| File | Role | Packets | FP | TP | FN | FPR | Recall |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for fm in first['per_file']:
        lines.append(
            f'| `{fm["name"]}` | `{fm["role"]}` | {fm["total_packets"]:,} | {fm["fp"]:,} | '
            f'{fm["tp"]:,} | {fm["fn"]:,} | {fmt_pct(fm["fpr"])} | {fmt_pct(fm["recall"])} |'
        )

    return '\n'.join(lines) + '\n'


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock-dir', type=Path, required=True)
    p.add_argument('--edge-root', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--attack-log', type=Path, default=None)
    p.add_argument('--precisions', nargs='+', default=['int8_ptq_mixed', 'fp32'])
    p.add_argument('--ort-threads', type=int, default=1)
    p.add_argument('--time-tolerance', type=float, default=0.25)
    p.add_argument('--realtime-profile', action='store_true')
    p.add_argument('--adaptive-behavior', action='store_true')
    p.add_argument('--continuous-stream', action='store_true')
    p.add_argument('--conformal-eefp', action='store_true')
    p.add_argument('--conformal-alpha', type=float, default=None)
    p.add_argument('--conformal-epsilon', type=float, default=None)
    p.add_argument('--skip-existing', action='store_true')
    args = p.parse_args()

    lock_dir = args.lock_dir.resolve()
    edge_root = args.edge_root.resolve()
    out_dir = args.out_dir.resolve()
    run_entry = edge_root / 'run_v8_edge.py'
    if not run_entry.is_file():
        raise SystemExit(f'[EVAL FAIL] Missing {run_entry}')

    lock_doc = verify_lock(lock_dir, args.attack_log.resolve() if args.attack_log else None)
    resolved_log = Path(lock_doc['_resolved_attack_log']) if lock_doc.get('_resolved_attack_log') else None
    events = load_attack_events(resolved_log)
    pkt_labels = (lock_dir / 'packet_labels.u8').read_bytes()
    tid_path = lock_dir / 'packet_type_ids.u8'
    pkt_type_ids = tid_path.read_bytes() if (lock_doc.get('artifacts', {}).get('packet_type_ids.u8') and tid_path.is_file()) else None
    attack_type_table = lock_doc.get('attack_type_table') or []
    pcap_paths = [entry['file'] for entry in lock_doc['inputs_pcaps']]

    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for prec in args.precisions:
        run_out = out_dir / f'run_{prec}'
        summary_file = run_out / 'summary.json'
        reuse = False
        if args.skip_existing and summary_file.is_file():
            s = json.loads(summary_file.read_text(encoding='utf-8'))
            if s.get('completed') and int(s.get('packets_emitted', -1)) == int(lock_doc['total_packets']):
                print(f'[EVAL] Reusing completed run for {prec} at {run_out}', flush=True)
                reuse = True
        if not reuse:
            if run_out.exists():
                raise SystemExit(
                    f'[EVAL FAIL] Output dir already exists and cannot be overwritten without --skip-existing (completed): {run_out}'
                )
            cmd = [
                sys.executable, str(run_entry),
                '--precision', prec,
                '--ort-threads', str(args.ort_threads),
                '--pcap', *pcap_paths,
                '--out', str(run_out),
            ]
            if args.realtime_profile:
                cmd.append('--realtime-profile')
            if args.adaptive_behavior:
                cmd.append('--adaptive-behavior')
            if args.continuous_stream:
                cmd.append('--continuous-stream')
            if args.conformal_eefp:
                cmd.append('--conformal-eefp')
            if args.conformal_alpha is not None:
                cmd.extend(['--conformal-alpha', str(args.conformal_alpha)])
            if args.conformal_epsilon is not None:
                cmd.extend(['--conformal-epsilon', str(args.conformal_epsilon)])
            print(f'[EVAL] Running {prec} on {len(pcap_paths)} locked PCAPs ({len(pkt_labels):,} pkts)...', flush=True)
            t0 = time.perf_counter()
            subprocess.check_call(cmd)
            print(f'[EVAL] Finished {prec} in {time.perf_counter() - t0:.1f}s', flush=True)

        runs.append(score_prediction_run(
            run_out, lock_doc, pkt_labels, events, args.time_tolerance,
            pkt_type_ids=pkt_type_ids, attack_type_table=attack_type_table,
        ))

    report = {
        'evaluated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'lock_verified': True,
        'lock_dir': str(lock_dir),
        'edge_root': str(edge_root),
        'total_packets': int(lock_doc['total_packets']),
        'total_flows': int(lock_doc['total_flows']),
        'ort_threads': args.ort_threads,
        'realtime_profile': bool(args.realtime_profile),
        'adaptive_behavior': bool(args.adaptive_behavior),
        'continuous_stream': bool(args.continuous_stream),
        'conformal_eefp': bool(args.conformal_eefp),
        'conformal_alpha': args.conformal_alpha,
        'conformal_epsilon': args.conformal_epsilon,
        'lock_artifacts': lock_doc['artifacts'],
        'runs': runs,
    }

    report_json = out_dir / 'T2_EVALUATION_REPORT.json'
    report_md = out_dir / 'T2_EVALUATION_REPORT.md'
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    report_md.write_text(render_markdown(report), encoding='utf-8')
    print(f'[EVAL DONE] Saved {report_json} and {report_md}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
