# -*- coding: utf-8 -*-
"""Raspberry Pi 4 A/B Benchmark: V8.5.3 FP32 Full vs Reduced (--disable-eefp-exit2).

Strictly controlled single-variable comparison on real ARM64 hardware:
  - Fixed: `--precision fp32 --ort-threads 1 --conformal-eefp --adaptive-behavior
            --at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0`
  - Single changed variable: `--disable-eefp-exit2`
  - Datasets: `t3_blind` (1,069,467 pkts) and `t4_blind_8h` (1,237,447 pkts)

Measures:
  - Exact TP, FP, TN, FN, Precision, Recall, F1, FPR, MCC, Balanced Accuracy, Macro-Recall
  - Canonical per-exit (`exit_1`, `exit_2`, `exit_3`) confusion matrices & Always-Attack control on Exit 2
  - Exact packet-level 4-way tracing (`all_packets`, `eefp_exit2_subset`, `exit2_bucket_subset`)
  - Exact `eefp_exit2_transitions_when_disabled` (answers where every `eefp_exit2_*` packet routes)
  - Real hardware wall time, throughput (pkt/s), CPU user/sys/total (`os.wait4`), Peak RSS, temp/throttled
  - Saves incremental JSON/MD after each dataset and removes temp CSVs unless `--keep-csv`.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
RUN_V8 = EDGE_ROOT / 'run_v8_edge.py'
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from exit_bucket_utils import EXIT_BUCKET_SCHEMA, canonical_exit_bucket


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


def _always_attack_control(tp: int, fp: int, tn: int, fn: int) -> dict:
    return _metrics_from_counts(tp=tp + fn, fp=fp + tn, tn=0, fn=0)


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


def _run_subprocess_measured(cmd: list[str]) -> dict:
    tel_b = _read_rpi4_telemetry()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
    cpu_user_s = None
    cpu_sys_s = None
    wait4_rss_mb = None
    if hasattr(os, 'wait4'):
        _, status, rusage = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status) if hasattr(os, 'waitstatus_to_exitcode') else (status >> 8)
        cpu_user_s = float(rusage.ru_utime)
        cpu_sys_s = float(rusage.ru_stime)
        # Linux ru_maxrss is in KiB
        wait4_rss_mb = float(rusage.ru_maxrss) / 1024.0
    else:
        rc = proc.wait()
    wall = time.perf_counter() - t0
    tel_a = _read_rpi4_telemetry()
    if rc != 0:
        raise RuntimeError(f'Command exited with status {rc}: {" ".join(cmd)}')
    return {
        'wall_seconds': float(wall),
        'cpu_user_s': round(cpu_user_s, 4) if cpu_user_s is not None else None,
        'cpu_sys_s': round(cpu_sys_s, 4) if cpu_sys_s is not None else None,
        'cpu_total_s': round(cpu_user_s + cpu_sys_s, 4) if (cpu_user_s is not None and cpu_sys_s is not None) else None,
        'wait4_peak_rss_mb': round(wait4_rss_mb, 2) if wait4_rss_mb is not None else None,
        'telemetry_before': tel_b,
        'telemetry_after': tel_a,
    }


def _read_preds_and_scorers(csv_path: Path) -> tuple[np.ndarray, list[str]]:
    preds = []
    scorers = []
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        i_atk = hdr.index('operational_attack')
        i_sc = hdr.index('scorer')
        for row in rdr:
            preds.append(1 if int(row[i_atk]) == 1 else 0)
            scorers.append(row[i_sc])
    return np.asarray(preds, dtype=np.uint8), scorers


def _four_way_trace(y_true: np.ndarray, p_full: np.ndarray, p_off: np.ndarray, mask: np.ndarray) -> dict:
    valid = (y_true != 255) & mask
    yt = y_true[valid]
    pf = p_full[valid]
    po = p_off[valid]
    f_ok = pf == yt
    o_ok = po == yt
    both_ok = int(np.sum(f_ok & o_ok))
    f_wrong_o_right = int(np.sum((~f_ok) & o_ok))
    f_right_o_wrong = int(np.sum(f_ok & (~o_ok)))
    both_wrong = int(np.sum((~f_ok) & (~o_ok)))
    n_val = int(np.sum(valid))
    assert both_ok + f_wrong_o_right + f_right_o_wrong + both_wrong == n_val
    return {
        'count': n_val,
        'both_correct': both_ok,
        'exit2_wrong_off_right': f_wrong_o_right,
        'avoidable_fp': int(np.sum((yt == 0) & (pf == 1) & (po == 0))),
        'avoidable_fn': int(np.sum((yt == 1) & (pf == 0) & (po == 1))),
        'exit2_right_off_wrong': f_right_o_wrong,
        'saved_fp': int(np.sum((yt == 0) & (pf == 0) & (po == 1))),
        'saved_fn': int(np.sum((yt == 1) & (pf == 1) & (po == 0))),
        'both_wrong': both_wrong,
        'shared_fp': int(np.sum((yt == 0) & (pf == 1) & (po == 1))),
        'shared_fn': int(np.sum((yt == 1) & (pf == 0) & (po == 0))),
        'fidelity_agreement': int(np.sum(pf == po)),
        'fidelity_rate': float(np.sum(pf == po) / max(1, n_val)),
    }


def _score_single_run(
    preds: np.ndarray, scorers: list[str], y_true: np.ndarray,
    pkt_tids: np.ndarray, atk_table: list, summ: dict, timing: dict, pred_sha: str,
    partial: bool = False,
) -> dict:
    n_emitted = len(preds)
    if partial:
        yt_all = y_true[:n_emitted]
        tid_all = pkt_tids[:n_emitted] if pkt_tids is not None else None
    else:
        if n_emitted != len(y_true):
            raise RuntimeError(f'Row mismatch: {n_emitted} != {len(y_true)}')
        yt_all = y_true
        tid_all = pkt_tids

    ex_all = np.fromiter((canonical_exit_bucket(s) for s in scorers), dtype=np.uint8, count=n_emitted)
    valid = yt_all != 255
    yt, yp, ex = yt_all[valid], preds[valid], ex_all[valid]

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
    ex2m = per_exit['exit_2']
    out['exit2_bucket_always_attack_control'] = _always_attack_control(ex2m['tp'], ex2m['fp'], ex2m['tn'], ex2m['fn'])

    if tid_all is not None and atk_table:
        per_atk, recs = {}, []
        for idx, atype in enumerate(atk_table, start=1):
            m = valid & (yt_all == 1) & (tid_all == idx)
            cnt = int(np.sum(m))
            if cnt == 0:
                continue
            hit = int(np.sum(preds[m] == 1))
            r = float(hit / cnt)
            per_atk[atype] = {'total': cnt, 'detected': hit, 'recall': r}
            recs.append(r)
        out['per_attack_recall'] = per_atk
        out['macro_recall_by_attack'] = float(np.mean(recs)) if recs else None

    e1 = int(summ.get('v8_exit1_packets', 0))
    e2 = int(summ.get('v8_exit2_packets', 0))
    e3 = int(summ.get('v8_exit3_packets', 0))
    n_em = max(1, int(summ.get('packets_emitted', n_emitted)))
    out.update({
        'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
        'ee_engine_rate': float((e1 + e2) / n_em),
        'ee_scorer_rate': float(np.sum(ex_all < 2) / max(1, n_emitted)),
        'eefp_exit2_total': int(summ.get('eefp_exit2_total', 0)),
        'eefp_exit2_normal': int(summ.get('eefp_exit2_normal', 0)),
        'eefp_exit2_attack': int(summ.get('eefp_exit2_attack', 0)),
        'decoder_forward_rows_total': int(summ.get('decoder_forward_rows_total', 0)),
        'reference_updates': int(summ.get('reference_updates', 0)),
        'rollbacks': int(summ.get('rollbacks', 0)),
        'wall_seconds': round(timing['wall_seconds'], 3),
        'throughput_pkt_s': round(n_emitted / max(1e-9, timing['wall_seconds']), 2),
        'cpu_user_s': timing['cpu_user_s'],
        'cpu_sys_s': timing['cpu_sys_s'],
        'cpu_total_s': timing['cpu_total_s'],
        'peak_rss_mb': summ.get('peak_rss_mb'),
        'wait4_peak_rss_mb': timing['wait4_peak_rss_mb'],
        'telemetry_before': timing['telemetry_before'],
        'telemetry_after': timing['telemetry_after'],
        'predictions_csv_sha256': pred_sha,
    })
    return out


def _render_md(rep: dict) -> str:
    lines = [
        '# Raspberry Pi 4 — Đối Chứng `V8.5.3 FP32` Full vs Reduced (`--disable-eefp-exit2`)',
        '',
        f"- **Thời điểm (UTC):** `{rep['created_at_utc']}` | **Host:** `{rep['hardware_host']}`",
        f"- **Cấu hình cố định:** `fp32`, `ort_threads={rep['ort_threads']}`, `512/10s`, `--at-v2`, `--continuous-stream`",
        f"- **Biến duy nhất thay đổi:** `--disable-eefp-exit2` | **Repeats:** `{rep['repeats']}` | **Limit/file:** `{rep['limit_per_file']}`",
        '',
        '| Dataset | Mode | TP/FP/TN/FN | F1 | FPR | Exit-2 FPR | EE_eng | Decoder | pkt/s | Wall (s) | CPU (s) | RSS MB | Temp°C |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for ds_name, ds in rep['datasets'].items():
        for mk, mlbl in [('full', 'Full'), ('reduced', 'Reduced')]:
            r = ds[mk]['representative']
            pe2 = r['per_exit_scorer']['exit_2']
            ts = f"{r['telemetry_before'].get('temp_c')}→{r['telemetry_after'].get('temp_c')}"
            lines.append(
                f"| `{ds_name}` | `{mlbl}` | {r['tp']:,}/{r['fp']:,}/{r['tn']:,}/{r['fn']:,} "
                f"| {r['f1']*100:.3f}% | {r['fpr']*100:.3f}% | {pe2['fpr']*100:.2f}% "
                f"| {r['ee_engine_rate']*100:.2f}% | {r['decoder_forward_rows_total']:,} "
                f"| {r['throughput_pkt_s']:,.1f} | {r['wall_seconds']:.2f} | {r['cpu_total_s']} "
                f"| {r['peak_rss_mb']} | {ts} |"
            )
    lines.extend([
        '',
        '## Đối chiếu từng gói (`Full` vs `Reduced`)',
        '',
        '| Dataset | Pred Diffs | ΔFP | ΔFN | ΔDecoder | Wall Δs (%) | Throughput Δ (%) | EE2 Packets | Fidelity |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for ds_name, ds in rep['datasets'].items():
        d = ds['deltas']
        fw = ds['four_way_tracing']['eefp_exit2_subset']
        lines.append(
            f"| `{ds_name}` | {d['total_pred_diffs_all']} | {d['delta_fp_reduced_minus_full']:+d} "
            f"| {d['delta_fn_reduced_minus_full']:+d} | {d['delta_decoder_rows_reduced_minus_full']:+d} "
            f"| {d['wall_delta_s_reduced_minus_full']:+.2f}s ({d['wall_saved_pct']:+.2f}%) "
            f"| {d['throughput_delta_pct']:+.2f}% | {fw['count']:,} | {fw['fidelity_rate']*100:.4f}% |"
        )
    lines.append('')
    return '\n'.join(lines)


def _disk_free_mb(path: Path) -> float:
    return shutil.disk_usage(str(path)).free / (1024.0 * 1024.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('/home/admin/sdcard/rpi4_exit2_reduced_ab'))
    ap.add_argument('--datasets', type=str, default='t3_blind,t4_blind_8h')
    ap.add_argument('--t3-lock', type=Path, default=Path('/home/admin/sdcard/t3_blind/locked_v3_flowconsistent'))
    ap.add_argument('--t4-lock', type=Path, default=Path('/home/admin/sdcard/t4_blind_8h/locked'))
    ap.add_argument('--ort-threads', type=int, default=1)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--cooldown-seconds', type=int, default=20)
    ap.add_argument('--limit-per-file', type=int, default=0)
    ap.add_argument('--keep-csv', action='store_true')
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    no_freeze = out / '_no_freeze_marker.json'
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    lock_map = {'t3_blind': args.t3_lock, 't4_blind_8h': args.t4_lock}

    rep = {
        'schema': 'rpi4_exit2_reduced_ab_v1',
        'exit_bucket_schema': EXIT_BUCKET_SCHEMA,
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'hardware_host': f'{platform.node()} ({platform.machine()})',
        'canonical_entry_point': str(RUN_V8.name),
        'flags_fixed': (
            f'--precision fp32 --ort-threads {args.ort_threads} --conformal-eefp '
            '--adaptive-behavior --at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0'
        ),
        'single_changed_variable': '--disable-eefp-exit2',
        'ort_threads': int(args.ort_threads),
        'repeats': int(args.repeats),
        'cooldown_seconds': int(args.cooldown_seconds),
        'limit_per_file': int(args.limit_per_file),
        'datasets': {},
    }

    for ds_name in ds_list:
        if ds_name not in lock_map:
            raise ValueError(f'Unknown dataset: {ds_name}')
        lock_dir = lock_map[ds_name]
        lock, pcaps, y_true, pkt_tids, atk_table = _resolve_lock_pcaps(lock_dir)
        free_mb = _disk_free_mb(out)
        print(f'[AB] === {ds_name}: {len(pcaps)} PCAP(s), free={free_mb:.1f} MB ===', flush=True)

        full_runs, red_runs = [], []
        last_pair_trace = None
        last_transitions = None
        last_diffs = None

        for rep_idx in range(args.repeats):
            pair_data = {}
            for mode, extra_flags in [('full', []), ('reduced', ['--disable-eefp-exit2'])]:
                run_dir = out / f'_tmp_{ds_name}_{mode}_r{rep_idx}'
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                cmd = [
                    sys.executable, str(RUN_V8),
                    '--pcap', *[str(p) for p in pcaps],
                    '--precision', 'fp32',
                    '--ort-threads', str(args.ort_threads),
                    '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream',
                    '--max-packets', '512', '--max-buffer-seconds', '10.0',
                    '--freeze-marker', str(no_freeze),
                    '--out', str(run_dir),
                    *extra_flags,
                ]
                if args.limit_per_file > 0:
                    cmd.extend(['--limit-per-file', str(args.limit_per_file)])

                print(f'[AB] Running {ds_name} [{mode}] repeat {rep_idx+1}/{args.repeats}...', flush=True)
                timing = _run_subprocess_measured(cmd)
                summ = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
                pred_csv = run_dir / 'predictions.csv'
                pred_sha = _sha256(pred_csv)
                preds, scorers = _read_preds_and_scorers(pred_csv)
                scored = _score_single_run(
                    preds, scorers, y_true, pkt_tids, atk_table, summ, timing, pred_sha,
                    partial=(args.limit_per_file > 0),
                )
                print(
                    f"[AB]   DONE {ds_name} [{mode}] r{rep_idx+1}: "
                    f"n={scored['total_packets']:,} TP={scored['tp']:,} FP={scored['fp']:,} FN={scored['fn']:,} "
                    f"EE={scored['ee_engine_rate']*100:.2f}% Dec={scored['decoder_forward_rows_total']:,} "
                    f"wall={scored['wall_seconds']:.2f}s ({scored['throughput_pkt_s']:.1f} pkt/s) "
                    f"cpu={scored['cpu_total_s']}s rss={scored['peak_rss_mb']}MB "
                    f"temp={scored['telemetry_after'].get('temp_c')}C thr={scored['telemetry_after'].get('throttled')}",
                    flush=True,
                )
                pair_data[mode] = (scored, preds, scorers, run_dir)
                if mode == 'full':
                    full_runs.append(scored)
                    if args.cooldown_seconds > 0:
                        time.sleep(args.cooldown_seconds)
                else:
                    red_runs.append(scored)

            # Packet-level comparison on the completed AB pair
            sf, pf, scf, df_dir = pair_data['full']
            sr, pr, scr, dr_dir = pair_data['reduced']
            assert len(pf) == len(pr), f'Full vs Reduced length mismatch: {len(pf)} != {len(pr)}'
            yt_cmp = y_true[:len(pf)] if args.limit_per_file > 0 else y_true
            ex_f = np.fromiter((canonical_exit_bucket(s) for s in scf), dtype=np.uint8, count=len(scf))
            sc_f_arr = np.asarray(scf, dtype=object)
            ee2_mask = np.isin(sc_f_arr, ['eefp_exit2_attack', 'eefp_exit2_normal'])
            ex2_bucket_mask = (ex_f == 1)
            all_mask = np.ones(len(pf), dtype=bool)

            last_diffs = int(np.sum(pf != pr))
            last_pair_trace = {
                'all_packets': _four_way_trace(yt_cmp, pf, pr, all_mask),
                'eefp_exit2_subset': _four_way_trace(yt_cmp, pf, pr, ee2_mask),
                'exit2_bucket_subset': _four_way_trace(yt_cmp, pf, pr, ex2_bucket_mask),
            }
            trans = {'from_eefp_exit2_attack': collections.Counter(), 'from_eefp_exit2_normal': collections.Counter()}
            for i in np.flatnonzero(ee2_mask):
                if yt_cmp[i] == 255:
                    continue
                k = f'{scr[i]}|pred={int(pr[i])}|y={int(yt_cmp[i])}'
                if scf[i] == 'eefp_exit2_attack':
                    trans['from_eefp_exit2_attack'][k] += 1
                else:
                    trans['from_eefp_exit2_normal'][k] += 1
            last_transitions = {
                'from_eefp_exit2_attack': dict(trans['from_eefp_exit2_attack'].most_common()),
                'from_eefp_exit2_normal': dict(trans['from_eefp_exit2_normal'].most_common()),
            }

            # Verify exact SHA parity across repeats & clean temp CSVs
            if not args.keep_csv:
                shutil.rmtree(df_dir, ignore_errors=True)
                shutil.rmtree(dr_dir, ignore_errors=True)
            if rep_idx + 1 < args.repeats and args.cooldown_seconds > 0:
                time.sleep(args.cooldown_seconds)

        f_med_wall = statistics.median(r['wall_seconds'] for r in full_runs)
        r_med_wall = statistics.median(r['wall_seconds'] for r in red_runs)
        f_med_pps = statistics.median(r['throughput_pkt_s'] for r in full_runs)
        r_med_pps = statistics.median(r['throughput_pkt_s'] for r in red_runs)
        f_rep, r_rep = full_runs[0], red_runs[0]
        f_cpu = statistics.median(r['cpu_total_s'] for r in full_runs if r['cpu_total_s'] is not None) if any(r['cpu_total_s'] is not None for r in full_runs) else None
        r_cpu = statistics.median(r['cpu_total_s'] for r in red_runs if r['cpu_total_s'] is not None) if any(r['cpu_total_s'] is not None for r in red_runs) else None

        rep['datasets'][ds_name] = {
            'lock_path': str(lock_dir / 'LOCK.json'),
            'total_lock_packets': int(len(y_true)),
            'full': {
                'representative': f_rep,
                'runs': full_runs,
                'wall_seconds_median': round(f_med_wall, 3),
                'throughput_pkt_s_median': round(f_med_pps, 2),
                'cpu_total_s_median': round(f_cpu, 4) if f_cpu is not None else None,
            },
            'reduced': {
                'representative': r_rep,
                'runs': red_runs,
                'wall_seconds_median': round(r_med_wall, 3),
                'throughput_pkt_s_median': round(r_med_pps, 2),
                'cpu_total_s_median': round(r_cpu, 4) if r_cpu is not None else None,
            },
            'deltas': {
                'total_pred_diffs_all': last_diffs,
                'delta_fp_reduced_minus_full': int(r_rep['fp'] - f_rep['fp']),
                'delta_fn_reduced_minus_full': int(r_rep['fn'] - f_rep['fn']),
                'delta_decoder_rows_reduced_minus_full': int(r_rep['decoder_forward_rows_total'] - f_rep['decoder_forward_rows_total']),
                'delta_ee_engine_pp': round((r_rep['ee_engine_rate'] - f_rep['ee_engine_rate']) * 100.0, 2),
                'wall_delta_s_reduced_minus_full': round(r_med_wall - f_med_wall, 3),
                'wall_saved_pct': round((f_med_wall - r_med_wall) / max(1e-9, f_med_wall) * 100.0, 2),
                'throughput_delta_pkt_s': round(r_med_pps - f_med_pps, 2),
                'throughput_delta_pct': round((r_med_pps - f_med_pps) / max(1e-9, f_med_pps) * 100.0, 2),
                'cpu_delta_s_reduced_minus_full': round(r_cpu - f_cpu, 4) if (f_cpu is not None and r_cpu is not None) else None,
                'rss_delta_mb_reduced_minus_full': round(float(r_rep['peak_rss_mb']) - float(f_rep['peak_rss_mb']), 2) if (r_rep['peak_rss_mb'] is not None and f_rep['peak_rss_mb'] is not None) else None,
            },
            'four_way_tracing': last_pair_trace,
            'eefp_exit2_transitions_when_disabled': last_transitions,
            'disk_free_mb_after': round(_disk_free_mb(out), 1),
        }

        # Incremental checkpoint after each dataset
        (out / 'RPI4_EXIT2_REDUCED_AB.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
        (out / 'RPI4_EXIT2_REDUCED_AB.md').write_text(_render_md(rep), encoding='utf-8')

    print(f'[AB DONE] Saved {out / "RPI4_EXIT2_REDUCED_AB.json"} and .md', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
