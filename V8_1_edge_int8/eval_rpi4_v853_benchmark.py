# -*- coding: utf-8 -*-
"""Group C (RPi4) — Canonical V8.5.3 FP32 & Q8_0 Benchmark on t4_blind_8h & t3_blind.

Runs canonical `run_v8_edge.py` (`--ort-threads 1 --conformal-eefp --adaptive-behavior
--at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0`) sequentially
for `fp32` (primary) and `int8_ptq_mixed` (W8A32 compression counterpart) on any
LOCK.json-sealed dataset directory (default: `t4_blind_8h` + `t3_blind` on `admin@Ras4`).

Captures:
  - Exact integer TP, FP, TN, FN, Precision, Recall, F1, FPR, MCC, Balanced Accuracy
  - Macro-Recall across attack types (when packet_type_ids.u8 exists)
  - Per-exit scorer confusion matrix & FPR (`exit_1`, `exit_2`, `exit_3`) — clears PENDING Pi 4 on t3_blind!
  - `ee_engine_rate`, `ee_scorer_rate`, `decoder_forward_rows_total`, `reference_updates`, `rollbacks`
  - Hardware telemetry (`vcgencmd measure_temp` / `get_throttled`), wall time, `throughput_pkt_s`, `peak_rss_mb`
  - SHA-256 of `predictions.csv` for exact cross-host parity check against PC
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
RUN_V8 = EDGE_ROOT / 'run_v8_edge.py'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _read_rpi4_telemetry() -> dict:
    vcg = shutil.which('vcgencmd')
    temp_c = None
    throttled = None
    if vcg:
        try:
            out_t = subprocess.check_output([vcg, 'measure_temp'], text=True, stderr=subprocess.DEVNULL).strip()
            m = re.search(r'temp=([0-9]+(?:\.[0-9]+)?)', out_t)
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


def _exit_bucket(scorer: str) -> int:
    s = (scorer or '').lower()
    if s.startswith('eefp_exit1'):
        return 0
    if s.startswith('eefp_exit2') or s in ('diversity_exit', 'quality_exit', 'benign_protocol'):
        return 1
    return 2


def _metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> dict:
    scored = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        'scored_packets': int(scored),
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'precision': float(prec), 'recall': float(rec), 'f1': float(f1),
        'fpr': float(fpr), 'balanced_accuracy': float(0.5 * (rec + tnr)), 'mcc': float(mcc),
    }


def _resolve_lock_pcaps(lock_dir: Path, pcaps_root: Path = None) -> tuple:
    lock_path = lock_dir / 'LOCK.json'
    if not lock_path.is_file():
        raise FileNotFoundError(f'Missing LOCK.json: {lock_path}')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    base_pcaps = pcaps_root if pcaps_root is not None else (lock_dir.parent / 'pcaps')
    pcaps = []
    for ent in lock['inputs_pcaps']:
        nm = ent['name']
        cands = []
        if ent.get('path'):
            cands.append(Path(ent['path']))
        if ent.get('role') == 'benign':
            cands.append(base_pcaps / 'benign' / nm)
        cands.extend([base_pcaps / nm, lock_dir / nm, lock_dir.parent / nm])
        found = next((c for c in cands if c.is_file()), None)
        if found is None:
            raise FileNotFoundError(f'Could not locate PCAP {nm!r} listed in {lock_path}; tried {[str(c) for c in cands]}')
        pcaps.append(found)
    y_true = np.fromfile(lock_dir / 'packet_labels.u8', dtype=np.uint8)
    tid_p = lock_dir / 'packet_type_ids.u8'
    pkt_tids = np.fromfile(tid_p, dtype=np.uint8) if tid_p.is_file() else None
    atk_table = list(lock.get('attack_type_table', []))
    return lock, pcaps, y_true, pkt_tids, atk_table


def _score_run(pred_csv: Path, y_true: np.ndarray, pkt_tids: np.ndarray = None, atk_table: list = None, partial: bool = False) -> dict:
    preds = []
    exits = []
    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        ip = hdr.index('operational_attack')
        isc = hdr.index('scorer')
        for row in rdr:
            preds.append(1 if int(row[ip]) == 1 else 0)
            exits.append(_exit_bucket(row[isc]))
    yp_all = np.asarray(preds, dtype=np.uint8)
    ex_all = np.asarray(exits, dtype=np.uint8)
    n_emitted = len(yp_all)
    if partial:
        yt_all = y_true[:n_emitted]
        tid_all = pkt_tids[:n_emitted] if pkt_tids is not None else None
    else:
        if n_emitted != len(y_true):
            raise RuntimeError(f'Row mismatch in {pred_csv}: {n_emitted} != {len(y_true)}')
        yt_all = y_true
        tid_all = pkt_tids

    valid = yt_all != 255
    yt, yp, ex = yt_all[valid], yp_all[valid], ex_all[valid]
    out = _metrics_from_counts(
        int(np.sum((yt == 1) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 0))),
        int(np.sum((yt == 1) & (yp == 0))),
    )
    out['total_packets'] = int(n_emitted)
    out['ignored_label_255'] = int(n_emitted - int(np.sum(valid)))

    per_exit = {}
    for b, lbl in [(0, 'exit_1'), (1, 'exit_2'), (2, 'exit_3')]:
        m = (ex == b)
        tot_b = int(np.sum(ex_all == b))
        per_exit[lbl] = {
            'total_packets_all': tot_b,
            'share_all': float(tot_b / max(1, n_emitted)),
            **_metrics_from_counts(
                int(np.sum(m & (yt == 1) & (yp == 1))),
                int(np.sum(m & (yt == 0) & (yp == 1))),
                int(np.sum(m & (yt == 0) & (yp == 0))),
                int(np.sum(m & (yt == 1) & (yp == 0))),
            ),
        }
    out['per_exit_scorer'] = per_exit
    out['ee_scorer_rate'] = float(np.sum(ex_all < 2) / max(1, n_emitted))

    if tid_all is not None and atk_table:
        per_atk = {}
        recs = []
        for idx, atype in enumerate(atk_table, start=1):
            m = valid & (yt_all == 1) & (tid_all == idx)
            cnt = int(np.sum(m))
            if cnt == 0:
                continue
            hit = int(np.sum(yp_all[m] == 1))
            r = float(hit / cnt)
            per_atk[atype] = {'total': cnt, 'detected': hit, 'recall': r}
            recs.append(r)
        out['per_attack_recall'] = per_atk
        out['macro_recall_by_attack'] = float(np.mean(recs)) if recs else None
    return out


def _render_md(rep: dict) -> str:
    lines = [
        '# Raspberry Pi 4 — Benchmark Chính Thức `V8.5.3` (`FP32` & `Q8_0 W8A32`)',
        '',
        f"- **Thời điểm (UTC):** `{rep['created_at_utc']}`",
        f"- **Host:** `{rep['hardware_host']}` | **ORT Threads:** `{rep['ort_threads']}` | **Limit/file:** `{rep['limit_per_file']}`",
        '',
        '| Dataset | Precision | TP/FP/TN/FN | F1 | FPR | MCC | Exit-1 FPR | Exit-2 FPR | Exit-3 FPR | EE_eng | pkt/s | RSS MB | Temp°C |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for ds_name, ds_info in rep['datasets'].items():
        for prec, r in ds_info['configs'].items():
            pe = r['per_exit_scorer']
            t_s = f"{r['telemetry_before'].get('temp_c')}→{r['telemetry_after'].get('temp_c')}"
            lines.append(
                f"| `{ds_name}` | `{prec}` | {r['tp']:,}/{r['fp']:,}/{r['tn']:,}/{r['fn']:,} "
                f"| {r['f1']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} "
                f"| {pe['exit_1']['fpr']*100:.3f}% | {pe['exit_2']['fpr']*100:.2f}% | {pe['exit_3']['fpr']*100:.2f}% "
                f"| {r['ee_engine_rate']*100:.2f}% | {r['throughput_pkt_s']:,.1f} | {r['peak_rss_mb']} | {t_s} |"
            )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--t4-lock-dir', type=Path, default=Path('/home/admin/sdcard/t4_blind_8h/locked'))
    ap.add_argument('--t4-pcaps-root', type=Path, default=None)
    ap.add_argument('--t3-lock-dir', type=Path, default=Path('/home/admin/sdcard/t3_blind/locked_v3_flowconsistent'))
    ap.add_argument('--t3-pcaps-root', type=Path, default=None)
    ap.add_argument('--precisions', nargs='+', default=['fp32', 'int8_ptq_mixed'])
    ap.add_argument('--ort-threads', type=int, default=1)
    ap.add_argument('--limit-per-file', type=int, default=0, help='>0 for fast dry-run testing')
    ap.add_argument('--keep-csv', action='store_true')
    ap.add_argument('--out', type=Path, default=Path('/home/admin/sdcard/rpi4_group_c/v853_bench'))
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    no_freeze = out / '_no_freeze_marker.json'
    targets = []
    if args.t4_lock_dir and (args.t4_lock_dir / 'LOCK.json').is_file():
        targets.append(('t4_blind_8h', args.t4_lock_dir, args.t4_pcaps_root))
    if args.t3_lock_dir and (args.t3_lock_dir / 'LOCK.json').is_file():
        targets.append(('t3_blind', args.t3_lock_dir, args.t3_pcaps_root))
    if not targets:
        raise FileNotFoundError(f'No valid LOCK.json found at {args.t4_lock_dir} or {args.t3_lock_dir}')

    datasets_out = {}
    for ds_name, lock_dir, pcaps_root in targets:
        lock, pcaps, y_true, pkt_tids, atk_table = _resolve_lock_pcaps(lock_dir, pcaps_root)
        cfgs = {}
        for prec in args.precisions:
            run_dir = out / f'_run_{ds_name}_{prec}'
            if run_dir.exists():
                shutil.rmtree(run_dir)
            cmd = [
                sys.executable, str(RUN_V8),
                '--pcap', *[str(p) for p in pcaps],
                '--precision', prec,
                '--ort-threads', str(args.ort_threads),
                '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream',
                '--max-packets', '512', '--max-buffer-seconds', '10.0',
                '--freeze-marker', str(no_freeze),
                '--out', str(run_dir),
            ]
            if args.limit_per_file > 0:
                cmd.extend(['--limit-per-file', str(args.limit_per_file)])
            tel_b = _read_rpi4_telemetry()
            print(f'[RPI4-V853] Running {ds_name} ({prec}) on {len(pcaps)} PCAP(s)...', flush=True)
            t0 = time.perf_counter()
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
            wall = time.perf_counter() - t0
            tel_a = _read_rpi4_telemetry()

            summ = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
            pred_csv = run_dir / 'predictions.csv'
            pred_sha = _sha256(pred_csv)
            metrics = _score_run(pred_csv, y_true, pkt_tids, atk_table, partial=(args.limit_per_file > 0))
            n_em = max(1, int(summ.get('packets_emitted', metrics['total_packets'])))
            e1 = int(summ.get('v8_exit1_packets', 0))
            e2 = int(summ.get('v8_exit2_packets', 0))
            e3 = int(summ.get('v8_exit3_packets', 0))
            metrics.update({
                'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
                'ee_engine_rate': float((e1 + e2) / n_em),
                'decoder_forward_rows_total': int(summ.get('decoder_forward_rows_total', 0)),
                'reference_updates': int(summ.get('reference_updates', 0)),
                'rollbacks': int(summ.get('rollbacks', 0)),
                'wall_seconds': round(wall, 3),
                'throughput_pkt_s': round(float(n_em / max(1e-6, wall)), 2),
                'peak_rss_mb': summ.get('peak_rss_mb'),
                'predictions_csv_sha256': pred_sha,
                'telemetry_before': tel_b,
                'telemetry_after': tel_a,
            })
            cfgs[prec] = metrics
            print(
                f'  [{ds_name}:{prec}] F1={metrics["f1"]*100:.3f}% FPR={metrics["fpr"]*100:.3f}% '
                f'EE_eng={metrics["ee_engine_rate"]*100:.2f}% {metrics["throughput_pkt_s"]:,.1f} pkt/s '
                f'RSS={metrics["peak_rss_mb"]}MB sha={pred_sha[:12]}...',
                flush=True,
            )
            if not args.keep_csv:
                shutil.rmtree(run_dir, ignore_errors=True)
        datasets_out[ds_name] = {
            'lock_path': str(lock_dir / 'LOCK.json'),
            'total_lock_packets': int(lock.get('total_packets', len(y_true))),
            'configs': cfgs,
        }

    report = {
        'schema': 'rpi4_v853_benchmark_v1',
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'hardware_host': f'{platform.node()} ({platform.machine()})',
        'ort_threads': int(args.ort_threads),
        'limit_per_file': int(args.limit_per_file),
        'canonical_entry_point': 'V8_1_edge_int8/run_v8_edge.py',
        'flags': '--conformal-eefp --adaptive-behavior --at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0',
        'datasets': datasets_out,
    }
    (out / 'RPI4_V853_BENCHMARK.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out / 'RPI4_V853_BENCHMARK.md').write_text(_render_md(report), encoding='utf-8')
    print(f'[RPI4-V853 DONE] Wrote {out / "RPI4_V853_BENCHMARK.json"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
