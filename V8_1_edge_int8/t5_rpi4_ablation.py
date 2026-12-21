# -*- coding: utf-8 -*-
"""T5.1 Interleaved Ablation Benchmark & T6 Metrics (PR-AUC / ROC-AUC) for Raspberry Pi 4.

Runs same-codebase interleaved ablation across:
  - t3_conformal_q8_0   (T3 Conformal + LTT, Q8_0 W8A32, AT on)
  - t3_conformal_fp32   (T3 Conformal + LTT, FP32 ONNX, AT on)
  - v85_supervised_q8_0 (V8.5 supervised EEFP, Q8_0 W8A32, AT on)
  - no_eefp_q8_0        (--disable-eefp, Q8_0 W8A32, AT on)
  - no_at_q8_0          (T3 Conformal + LTT, Q8_0 W8A32, AT off via --fixed)

Protocol (per advisor spec T5 & Section 5):
  1. Verify LOCK.json SHA-256 manifests before running.
  2. Discard 1 warm-up run (unless --skip-warmup).
  3. Execute R repeats (default 5) in rotating interleaved order to cancel thermal/background drift.
  4. Report median +/- SD and mean +/- SD for F1, Precision, Recall, FPR, PR-AUC, ROC-AUC,
     EE%, decoder rows, processing time, throughput (pkt/s), Peak RSS, CPU temp/throttle.
  5. Record power telemetry honestly as NOT_MEASURED unless an external hardware meter is used.
"""
import argparse
import csv
import datetime
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import dpkt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent

CONFIG_SPECS = {
    't3_conformal_q8_0': {
        'label': 'T3 Conformal + AT (Q8_0 W8A32)',
        'flags': ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp'],
    },
    't3_conformal_fp32': {
        'label': 'T3 Conformal + AT (ONNX FP32)',
        'flags': ['--precision', 'fp32', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp'],
    },
    'v85_supervised_q8_0': {
        'label': 'V8.5 Supervised EEFP + AT (Q8_0 W8A32)',
        'flags': ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream'],
    },
    'no_eefp_q8_0': {
        'label': 'No Early-Exit + AT (Q8_0 W8A32)',
        'flags': ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream', '--disable-eefp'],
    },
    'no_at_q8_0': {
        'label': 'T3 Conformal, No AT (Q8_0 W8A32)',
        'flags': ['--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--fixed'],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def read_rpi4_telemetry() -> dict:
    vcg = shutil.which('vcgencmd')
    temp_c = None
    throttled = None
    if vcg:
        try:
            out_t = subprocess.check_output([vcg, 'measure_temp'], text=True, stderr=subprocess.DEVNULL).strip()
            m = re.search(r"temp=([0-9]+(?:\.[0-9]+)?)", out_t)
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


def resolve_attack_log(lock_dir: Path, lock_doc: dict) -> Path:
    candidates = [lock_dir / 'attack_log.csv', lock_dir.parent / 'pcaps' / 'attack_log.csv']
    for item in lock_doc.get('inputs_pcaps', []):
        if item.get('role') == 'attack_mix':
            candidates.append(Path(item['file']).parent / 'attack_log.csv')
    for c in candidates:
        if c.is_file():
            return c
    return None


def verify_locked_dataset(lock_dir: Path) -> dict:
    lock_path = lock_dir / 'LOCK.json'
    if not lock_path.is_file():
        raise SystemExit(f'[LOCK FAIL] Missing {lock_path}')
    lock_doc = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock_doc.get('locked_before_first_model_run') is not True:
        raise SystemExit('[LOCK FAIL] locked_before_first_model_run != true')
    for entry in lock_doc.get('inputs_pcaps', []):
        p = _resolve_locked_pcap(lock_dir, entry)
        if not p.is_file():
            raise SystemExit(f'[LOCK FAIL] Missing PCAP: {p}')
        actual = sha256_file(p)
        if actual != entry['sha256']:
            raise SystemExit(f'[LOCK FAIL] PCAP SHA-256 mismatch for {p.name}')
        entry['file'] = str(p)
    artifacts = lock_doc.get('artifacts', {})
    for name in ('flow_labels.csv', 'packet_labels.u8', 'sample_50_flows_audit.csv'):
        expected = artifacts.get(name)
        ap = lock_dir / name
        if not expected or not ap.is_file() or sha256_file(ap) != expected:
            raise SystemExit(f'[LOCK FAIL] Artifact mismatch/missing for {name}')
    tid_sha = artifacts.get('packet_type_ids.u8')
    if tid_sha:
        tp = lock_dir / 'packet_type_ids.u8'
        if not tp.is_file() or sha256_file(tp) != tid_sha:
            raise SystemExit('[LOCK FAIL] packet_type_ids.u8 SHA-256 mismatch')
    log_sha = artifacts.get('attack_log.csv')
    resolved_log = resolve_attack_log(lock_dir, lock_doc)
    if log_sha:
        if resolved_log is None or sha256_file(resolved_log) != log_sha:
            raise SystemExit('[LOCK FAIL] attack_log.csv SHA-256 mismatch')
    lock_doc['_resolved_attack_log'] = str(resolved_log) if resolved_log else None
    return lock_doc


def load_attack_events(csv_path: Path) -> list:
    events = []
    if csv_path is None or not csv_path.is_file():
        return events
    with csv_path.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            events.append({
                'attack_id': row['attack_id'],
                'attack_type': row['attack_type'],
                'attacker_ip': row['attacker_ip'].strip(),
                'target_ip': (row.get('target_ip') or '').strip(),
                'start_epoch': float(row['start_epoch']),
                'end_epoch': float(row['end_epoch']),
            })
    return events


def _open_pcap_writer_link(pcap_path: Path):
    f = pcap_path.open('rb')
    magic = f.read(4)
    f.seek(0)
    if magic == b'\x0a\x0d\x0d\x0a':
        r = dpkt.pcapng.Reader(f)
    else:
        r = dpkt.pcap.Reader(f)
    return f, r.datalink(), r


def create_stratified_locked_slice(lock_dir: Path, lock_doc: dict, slice_packets: int, slice_root: Path) -> Path:
    """Create a smaller deterministic locked sub-PCAP preserving benign + every attack interval."""
    slice_pcaps = slice_root / 'pcaps'
    slice_locked = slice_root / 'locked'
    if slice_root.exists():
        shutil.rmtree(slice_root)
    slice_pcaps.mkdir(parents=True, exist_ok=True)

    resolved_log = Path(lock_doc['_resolved_attack_log']) if lock_doc.get('_resolved_attack_log') else None
    events = load_attack_events(resolved_log)
    pkt_labels = (lock_dir / 'packet_labels.u8').read_bytes()
    tid_path = lock_dir / 'packet_type_ids.u8'
    pkt_tids = tid_path.read_bytes() if (lock_doc.get('artifacts', {}).get('packet_type_ids.u8') and tid_path.is_file()) else None
    type_table = lock_doc.get('attack_type_table') or []

    inputs = lock_doc['inputs_pcaps']
    benign_entries = [e for e in inputs if e['role'] == 'benign']
    atk_entries = [e for e in inputs if e['role'] == 'attack_mix']

    total_all = max(1, int(lock_doc['total_packets']))
    total_benign_phase = sum(e['packets'] for e in benign_entries)
    benign_quota = min(total_benign_phase, max(2000, int(slice_packets * max(0.15, total_benign_phase / total_all))))
    atk_quota = max(2000, slice_packets - benign_quota)

    offset = 0
    file_ranges = []
    for e in inputs:
        file_ranges.append((offset, offset + int(e['packets'])))
        offset += int(e['packets'])

    benign_out_paths = []
    if benign_entries:
        per_file = max(1, benign_quota // len(benign_entries))
        for idx, e in enumerate(inputs):
            if e['role'] != 'benign':
                continue
            out_p = slice_pcaps / e['name']
            benign_out_paths.append(out_p)
            f, link, reader = _open_pcap_writer_link(Path(e['file']))
            try:
                with out_p.open('wb') as wf:
                    w = dpkt.pcap.Writer(wf, linktype=link)
                    for k, (ts, buf) in enumerate(reader):
                        if k >= per_file:
                            break
                        w.writepkt(buf, ts=float(ts))
            finally:
                f.close()

    atk_out_paths = []
    if atk_entries:
        distinct_types = sorted({ev['attack_type'] for ev in events}) if events else ['attack']
        per_type_cap = max(200, (atk_quota * 4) // max(5, 5 * len(distinct_types)))
        mix_benign_cap = max(200, atk_quota - per_type_cap * len(distinct_types))
        for idx, e in enumerate(inputs):
            if e['role'] != 'attack_mix':
                continue
            f_start, _ = file_ranges[idx]
            out_p = slice_pcaps / e['name']
            atk_out_paths.append(out_p)
            type_taken = {}
            mix_benign_taken = 0
            f, link, reader = _open_pcap_writer_link(Path(e['file']))
            try:
                with out_p.open('wb') as wf:
                    w = dpkt.pcap.Writer(wf, linktype=link)
                    for k, (ts, buf) in enumerate(reader):
                        gidx = f_start + k
                        lbl = pkt_labels[gidx]
                        if lbl == 0:
                            if mix_benign_taken < mix_benign_cap:
                                w.writepkt(buf, ts=float(ts))
                                mix_benign_taken += 1
                        else:
                            if pkt_tids is not None and type_table and 0 < pkt_tids[gidx] <= len(type_table):
                                atype = type_table[pkt_tids[gidx] - 1]
                            else:
                                atype = 'attack'
                                for ev in events:
                                    if ev['start_epoch'] - 0.25 <= float(ts) <= ev['end_epoch'] + 0.25:
                                        atype = ev['attack_type']
                                        break
                            if type_taken.get(atype, 0) < per_type_cap:
                                w.writepkt(buf, ts=float(ts))
                                type_taken[atype] = type_taken.get(atype, 0) + 1
            finally:
                f.close()

    t2_labeler = DATN_ROOT / 'T2_mqtt_testbed' / 'label_and_lock.py'
    if not t2_labeler.is_file():
        raise FileNotFoundError(f'Missing {t2_labeler} required for --slice-packets locking')
    cmd = [sys.executable, str(t2_labeler)]
    if benign_out_paths:
        cmd.extend(['--benign-pcaps', *[str(p) for p in benign_out_paths]])
    if atk_out_paths:
        cmd.extend(['--attack-pcap', *[str(p) for p in atk_out_paths]])
    if resolved_log is not None:
        log_copy = slice_pcaps / 'attack_log.csv'
        shutil.copy2(resolved_log, log_copy)
        cmd.extend(['--attack-log', str(log_copy)])
    cmd.extend(['--out-dir', str(slice_locked)])
    subprocess.check_call(cmd)
    return slice_locked


def score_run(run_dir: Path, pkt_labels: bytes) -> dict:
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    if not summary.get('completed'):
        raise RuntimeError(f'Run {run_dir} did not finish with completed=true')
    n = len(pkt_labels)
    y_true = np.frombuffer(pkt_labels, dtype=np.uint8)
    y_pred = np.zeros(n, dtype=np.uint8)
    scores = np.zeros(n, dtype=np.float64)
    seen = 0
    with (run_dir / 'predictions.csv').open('r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        hdr = next(reader)
        i_pkt = hdr.index('global_packet_index')
        i_pred = hdr.index('operational_attack')
        i_sc = hdr.index('score')
        for row in reader:
            gi = int(row[i_pkt])
            if gi != seen:
                raise RuntimeError(f'Out-of-order row {gi} != {seen} in {run_dir}')
            y_pred[gi] = 1 if int(row[i_pred]) == 1 else 0
            scores[gi] = float(row[i_sc])
            seen += 1
    if seen != n:
        raise RuntimeError(f'Expected {n} rows in {run_dir}, got {seen}')

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    clean_scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)
    pos_count = int(np.sum(y_true == 1))
    pr_auc = float(average_precision_score(y_true, clean_scores)) if 0 < pos_count < n else None
    roc_auc = float(roc_auc_score(y_true, clean_scores)) if 0 < pos_count < n else None

    proc_s = float(summary['processing_seconds'])
    pred_sha256 = hashlib.sha256(y_pred.tobytes()).hexdigest()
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
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'early_exit_packets': int(summary.get('early_exit_packets', 0)),
        'early_exit_rate': float(summary.get('early_exit_packets', 0)) / max(1, n),
        'decoder_rows': int(summary.get('decoder_forward_rows_total', 0)),
        'processing_seconds': proc_s,
        'throughput_pkt_s': n / max(1e-9, proc_s),
        'peak_rss_mb': float(summary.get('peak_rss_mb', 0.0) or 0.0),
        'onnx_model_bytes': int(summary.get('onnx_model_bytes', 0)),
        'warmup_windows': int(summary.get('warmup_windows', 0)),
        'reference_updates': int(summary.get('reference_updates', 0)),
        'rollbacks': int(summary.get('rollbacks', 0)),
        'pred_sha256': pred_sha256,
    }


def _agg(vals: list) -> dict:
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return {'median': None, 'mean': None, 'std': None, 'min': None, 'max': None}
    sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        'median': statistics.median(vals),
        'mean': statistics.mean(vals),
        'std': sd,
        'min': min(vals),
        'max': max(vals),
    }


def render_markdown(report: dict) -> str:
    lines = [
        '# Báo cáo T5.1 — Ablation Công bằng & T6 PR-AUC/ROC-AUC trên Raspberry Pi 4',
        '',
        f'- **Thời điểm:** `{report["evaluated_at_utc"]}`',
        f'- **Tập kiểm định:** `{report["lock_dir"]}` (`{report["total_packets"]:,}` gói, `LOCK.json` verified)',
        f'- **Giao thức đo:** `{report["repeats"]}` lần lặp xen kẽ (rotated order), `warm-up discarded = {not report["skip_warmup"]}`, `--ort-threads {report["ort_threads"]}`',
        f'- **Đo năng lượng (J/gói):** `{report["power_measurement"]["status"]}` ({report["power_measurement"]["reason"]})',
        '',
        '| Cấu hình | ONNX (B) | Precision | Recall | F1 | FPR | PR-AUC | ROC-AUC | EE% | Time median ± SD (s) | Speed (pkt/s) | Peak RSS (MB) | Parity |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|',
    ]
    for cname, agg in report['summary_by_config'].items():
        first = agg['representative']
        t_med = agg['processing_seconds']['median']
        t_sd = agg['processing_seconds']['std']
        sp_med = agg['throughput_pkt_s']['median']
        rss_med = agg['peak_rss_mb']['median']
        pr_str = f'{first["pr_auc"]:.6f}' if first['pr_auc'] is not None else 'N/A'
        roc_str = f'{first["roc_auc"]:.6f}' if first['roc_auc'] is not None else 'N/A'
        lines.append(
            f'| `{cname}` | {first["onnx_model_bytes"]:,} | '
            f'{first["precision"]*100:.3f}% | {first["recall"]*100:.3f}% | {first["f1"]*100:.3f}% | '
            f'{first["fpr"]*100:.3f}% | {pr_str} | {roc_str} | {first["early_exit_rate"]*100:.2f}% | '
            f'{t_med:.2f} ± {t_sd:.2f} | {sp_med:.1f} | {rss_med:.2f} | '
            f'{"OK" if agg["repeat_prediction_parity"] else "MISMATCH"} |'
        )
    return '\n'.join(lines) + '\n'


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 't5_ablation')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--ort-threads', type=int, default=1)
    p.add_argument('--slice-packets', type=int, default=0,
                   help='Optional deterministic stratified sub-PCAP packet cap (>0 extracts a fresh locked slice)')
    p.add_argument('--skip-warmup', action='store_true')
    p.add_argument('--configs', nargs='+', choices=list(CONFIG_SPECS.keys()), default=list(CONFIG_SPECS.keys()))
    args = p.parse_args()

    out_dir = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lock_dir = args.lock_dir.resolve()
    lock_doc = verify_locked_dataset(lock_dir)
    if args.slice_packets > 0 and args.slice_packets < int(lock_doc['total_packets']):
        print(f'[T5-ABLATION] Creating stratified {args.slice_packets:,}-packet locked slice...', flush=True)
        lock_dir = create_stratified_locked_slice(lock_dir, lock_doc, args.slice_packets, out_dir / 'slice_data')
        lock_doc = verify_locked_dataset(lock_dir)

    pkt_labels = (lock_dir / 'packet_labels.u8').read_bytes()
    pcap_paths = [entry['file'] for entry in lock_doc['inputs_pcaps']]
    run_entry = EDGE_ROOT / 'run_v8_edge.py'

    if not args.skip_warmup:
        warm_out = out_dir / 'warmup_discarded'
        warm_spec = CONFIG_SPECS[args.configs[0]]
        print(f'[T5-ABLATION] Running 1 discarded warm-up pass ({args.configs[0]})...', flush=True)
        subprocess.check_call([
            sys.executable, str(run_entry),
            '--ort-threads', str(args.ort_threads),
            *warm_spec['flags'],
            '--pcap', *pcap_paths,
            '--out', str(warm_out),
        ], stdout=subprocess.DEVNULL)

    raw_runs = {c: [] for c in args.configs}
    for rep in range(args.repeats):
        order = args.configs[rep % len(args.configs):] + args.configs[:rep % len(args.configs)]
        print(f'[T5-ABLATION] Round {rep + 1}/{args.repeats} interleaved order={order}', flush=True)
        for cname in order:
            spec = CONFIG_SPECS[cname]
            run_out = out_dir / 'runs' / f'{cname}_rep{rep + 1}'
            pre_tel = read_rpi4_telemetry()
            t0 = time.perf_counter()
            subprocess.check_call([
                sys.executable, str(run_entry),
                '--ort-threads', str(args.ort_threads),
                *spec['flags'],
                '--pcap', *pcap_paths,
                '--out', str(run_out),
            ], stdout=subprocess.DEVNULL)
            wall_s = time.perf_counter() - t0
            post_tel = read_rpi4_telemetry()
            metrics = score_run(run_out, pkt_labels)
            metrics.update({
                'config': cname,
                'repeat': rep + 1,
                'wall_seconds': wall_s,
                'pre_telemetry': pre_tel,
                'post_telemetry': post_tel,
                'run_dir': str(run_out),
            })
            raw_runs[cname].append(metrics)
            print(
                f'  [{cname} #{rep + 1}] F1={metrics["f1"]*100:.3f}% FPR={metrics["fpr"]*100:.3f}% '
                f'Time={metrics["processing_seconds"]:.2f}s ({metrics["throughput_pkt_s"]:.1f} pkt/s) '
                f'RSS={metrics["peak_rss_mb"]:.2f} MB temp={post_tel["temp_c"]}',
                flush=True,
            )

    summary_by_config = {}
    for cname in args.configs:
        runs = raw_runs[cname]
        hashes = {r['pred_sha256'] for r in runs}
        summary_by_config[cname] = {
            'label': CONFIG_SPECS[cname]['label'],
            'flags': CONFIG_SPECS[cname]['flags'],
            'repeat_prediction_parity': len(hashes) == 1,
            'representative': runs[0],
            'processing_seconds': _agg([r['processing_seconds'] for r in runs]),
            'wall_seconds': _agg([r['wall_seconds'] for r in runs]),
            'throughput_pkt_s': _agg([r['throughput_pkt_s'] for r in runs]),
            'peak_rss_mb': _agg([r['peak_rss_mb'] for r in runs]),
            'temp_after_c': _agg([r['post_telemetry']['temp_c'] for r in runs]),
            'f1': _agg([r['f1'] for r in runs]),
            'fpr': _agg([r['fpr'] for r in runs]),
            'pr_auc': _agg([r['pr_auc'] for r in runs]),
            'roc_auc': _agg([r['roc_auc'] for r in runs]),
        }

    report = {
        'evaluated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'lock_dir': str(lock_dir),
        'total_packets': int(lock_doc['total_packets']),
        'total_flows': int(lock_doc['total_flows']),
        'repeats': int(args.repeats),
        'ort_threads': int(args.ort_threads),
        'skip_warmup': bool(args.skip_warmup),
        'power_measurement': {
            'status': 'NOT_MEASURED',
            'reason': 'No USB power meter (UM25C) or INA219 hardware sensor available',
        },
        'summary_by_config': summary_by_config,
        'raw_runs': raw_runs,
    }
    (out_dir / 'T5_ABLATION_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'T5_ABLATION_REPORT.md').write_text(render_markdown(report), encoding='utf-8')
    print(f'[T5-ABLATION DONE] Saved -> {out_dir / "T5_ABLATION_REPORT.md"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
