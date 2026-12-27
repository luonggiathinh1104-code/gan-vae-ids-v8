# -*- coding: utf-8 -*-
"""Raspberry Pi 4 Hardware Evaluation of DEFAULT Pure-AI V8.5.3 FP32 (0 attack rules).

Evaluates default `run_v8_edge.py` (NO --legacy-attack-rules) sequentially on:
  - `t3_blind` (`1,069,467` packets)
  - `t4_blind_8h` (`1,237,447` packets)
Captures exact TP/FP/TN/FN, per-exit (`canonical_v1`), per-attack Recall (8 types),
scorer counts (verifies 0 attack-rule scorer rows), CPU time, wall time, throughput,
Peak RSS, and Pi 4 temp/throttled telemetry. Deletes temp CSVs after scoring/SHA-256.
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

FORBIDDEN_ATTACK_RULE_SCORERS = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}
BENIGN_HELPER_EXACT = {'session_quality_packet_control', 'empty_push_source', 'rtp_prior_reference'}


def _is_benign_helper_scorer(sc: str) -> bool:
    return sc in BENIGN_HELPER_EXACT or (sc.startswith('benign_') and sc.endswith('_profile'))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _telemetry() -> dict:
    vcg = shutil.which('vcgencmd')
    temp_c, throttled = None, None
    if vcg:
        try:
            m = re.search(r'temp=([0-9]+(?:\.[0-9]+)?)', subprocess.check_output([vcg, 'measure_temp'], text=True, stderr=subprocess.DEVNULL).strip())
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


def _metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / d if d else 0.0
    return {
        'scored_packets': int(tp + fp + tn + fn),
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'precision': float(prec), 'recall': float(rec), 'f1': float(f1),
        'fpr': float(fpr), 'balanced_accuracy': float(0.5 * (rec + tnr)), 'mcc': float(mcc),
    }


def _resolve_lock(lock_dir: Path) -> tuple:
    lock = json.loads((lock_dir / 'LOCK.json').read_text(encoding='utf-8'))
    base_pcaps = lock_dir.parent / 'pcaps'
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
            raise FileNotFoundError(f'Missing PCAP {nm}')
        pcaps.append(found)
    y_true = np.fromfile(lock_dir / 'packet_labels.u8', dtype=np.uint8)
    tid_p = lock_dir / 'packet_type_ids.u8'
    pkt_tids = np.fromfile(tid_p, dtype=np.uint8) if tid_p.is_file() else None
    return lock, pcaps, y_true, pkt_tids, list(lock.get('attack_type_table', []))


def _run_cmd(cmd: list[str]) -> dict:
    tb = _telemetry()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
    cpu_u = cpu_s = w4_rss = None
    if hasattr(os, 'wait4'):
        _, st, ru = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(st) if hasattr(os, 'waitstatus_to_exitcode') else (st >> 8)
        cpu_u, cpu_s = float(ru.ru_utime), float(ru.ru_stime)
        w4_rss = float(ru.ru_maxrss) / 1024.0
    else:
        rc = proc.wait()
    wall = time.perf_counter() - t0
    ta = _telemetry()
    if rc != 0:
        raise RuntimeError(f'Run failed (rc={rc})')
    return {
        'wall_seconds': round(wall, 3),
        'cpu_total_s': round(cpu_u + cpu_s, 4) if (cpu_u is not None and cpu_s is not None) else None,
        'wait4_peak_rss_mb': round(w4_rss, 2) if w4_rss is not None else None,
        'telemetry_before': tb,
        'telemetry_after': ta,
    }


def _render_md(rep: dict) -> str:
    lines = [
        '# Raspberry Pi 4 — `V8.5.3 FP32 Pure-AI` (Mặc Định Mới, `0` Luật Phát Hiện Tấn Công)',
        '',
        f"- **Thời điểm (UTC):** `{rep['created_at_utc']}` | **Host:** `{rep['hardware_host']}`",
        '- **Cấu hình:** `fp32`, `ort_threads=1`, `512/10s`, `--at-v2`, `--continuous-stream` *(KHÔNG `--legacy-attack-rules`)*',
        '',
        '| Dataset | TP/FP/TN/FN | F1 | Recall | FPR | MCC | MacRec(8) | EE_eng | Decoder | pkt/s | Wall (s) | RSS MB | Temp°C |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for ds_name, r in rep['datasets'].items():
        mr = f"{r['macro_recall_by_attack']*100:.2f}%" if r.get('macro_recall_by_attack') is not None else 'N/A'
        ts = f"{r['telemetry_before'].get('temp_c')}→{r['telemetry_after'].get('temp_c')}"
        lines.append(
            f"| `{ds_name}` | {r['tp']:,}/{r['fp']:,}/{r['tn']:,}/{r['fn']:,} "
            f"| {r['f1']*100:.3f}% | {r['recall']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} | {mr} "
            f"| {r['ee_engine_rate']*100:.2f}% | {r['decoder_forward_rows_total']:,} "
            f"| {r['throughput_pkt_s']:,.1f} | {r['wall_seconds']:.2f} | {r['peak_rss_mb']} | {ts} |"
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('/home/admin/sdcard/rpi4_strict_pure_ai_clean_eefp'))
    ap.add_argument('--out-stem', type=str, default='RPI4_STRICT_PURE_AI_CLEAN_EEFP')
    ap.add_argument('--datasets', type=str, default='t3_blind,t4_blind_8h')
    ap.add_argument('--limit-per-file', type=int, default=0)
    ap.add_argument('--cooldown-seconds', type=int, default=15)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    no_freeze = out / '_no_freeze_marker.json'
    locks = {
        't3_blind': Path('/home/admin/sdcard/t3_blind/locked_v3_flowconsistent'),
        't4_blind_8h': Path('/home/admin/sdcard/t4_blind_8h/locked'),
    }
    rep = {
        'schema': 'rpi4_v853_strict_pure_ai_clean_eefp_v1',
        'exit_bucket_schema': EXIT_BUCKET_SCHEMA,
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'hardware_host': f'{platform.node()} ({platform.machine()})',
        'mode': 'default_strict_pure_ai_clean6_eefp',
        'limit_per_file': int(args.limit_per_file),
        'datasets': {},
    }

    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    for idx, ds_name in enumerate(ds_list):
        lock, pcaps, y_true, pkt_tids, atk_table = _resolve_lock(locks[ds_name])
        run_dir = out / f'_tmp_{ds_name}'
        if run_dir.exists():
            shutil.rmtree(run_dir)
        cmd = [
            sys.executable, str(RUN_V8),
            '--pcap', *[str(p) for p in pcaps],
            '--precision', 'fp32', '--ort-threads', '1',
            '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream',
            '--max-packets', '512', '--max-buffer-seconds', '10.0',
            '--freeze-marker', str(no_freeze), '--out', str(run_dir),
        ]
        if args.limit_per_file > 0:
            cmd.extend(['--limit-per-file', str(args.limit_per_file)])

        print(f'[PI4-PURE-AI] Running {ds_name} ({len(pcaps)} PCAPs)...', flush=True)
        tm = _run_cmd(cmd)
        summ = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
        pred_csv = run_dir / 'predictions.csv'
        pred_sha = _sha256(pred_csv)

        preds, ex_list = [], []
        sc_counts = collections.Counter()
        with pred_csv.open('r', encoding='utf-8', newline='') as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            i_atk, i_sc = hdr.index('operational_attack'), hdr.index('scorer')
            for row in rdr:
                preds.append(1 if int(row[i_atk]) == 1 else 0)
                sc = row[i_sc]
                sc_counts[sc] += 1
                ex_list.append(canonical_exit_bucket(sc))

        yp_all = np.asarray(preds, dtype=np.uint8)
        ex_all = np.asarray(ex_list, dtype=np.uint8)
        n_em = len(yp_all)
        yt_all = y_true[:n_em] if args.limit_per_file > 0 else y_true
        tid_all = (pkt_tids[:n_em] if args.limit_per_file > 0 else pkt_tids) if pkt_tids is not None else None
        if args.limit_per_file == 0 and n_em != len(y_true):
            raise RuntimeError(f'Row mismatch {ds_name}: {n_em} != {len(y_true)}')

        valid = yt_all != 255
        yt, yp, ex = yt_all[valid], yp_all[valid], ex_all[valid]
        res = _metrics(
            int(np.sum((yt == 1) & (yp == 1))),
            int(np.sum((yt == 0) & (yp == 1))),
            int(np.sum((yt == 0) & (yp == 0))),
            int(np.sum((yt == 1) & (yp == 0))),
        )
        res['total_packets'] = int(n_em)
        per_exit = {}
        for b, lbl in [(0, 'exit_1'), (1, 'exit_2'), (2, 'exit_3')]:
            m = (ex == b)
            tot_b = int(np.sum(ex_all == b))
            per_exit[lbl] = {
                'total_packets_all': tot_b,
                'share_all': float(tot_b / max(1, n_em)),
                **_metrics(
                    int(np.sum(m & (yt == 1) & (yp == 1))),
                    int(np.sum(m & (yt == 0) & (yp == 1))),
                    int(np.sum(m & (yt == 0) & (yp == 0))),
                    int(np.sum(m & (yt == 1) & (yp == 0))),
                ),
            }
        res['per_exit_scorer'] = per_exit

        if tid_all is not None and atk_table:
            per_atk, recs = {}, []
            for a_idx, atype in enumerate(atk_table, start=1):
                m = valid & (yt_all == 1) & (tid_all == a_idx)
                cnt = int(np.sum(m))
                if cnt == 0:
                    continue
                hit = int(np.sum(yp_all[m] == 1))
                r = float(hit / cnt)
                per_atk[atype] = {'total': cnt, 'detected': hit, 'recall': r}
                recs.append(r)
            res['per_attack_recall'] = per_atk
            res['macro_recall_by_attack'] = float(np.mean(recs)) if recs else None

        n_win = pure_win = strict_win = 0
        with (run_dir / 'windows.jsonl').open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                w = json.loads(line)
                n_win += 1
                if w.get('pure_ai') is True:
                    pure_win += 1
                if w.get('strict_pure_ai') is True:
                    strict_win += 1

        forbad = sum(sc_counts.get(s, 0) for s in FORBIDDEN_ATTACK_RULE_SCORERS)
        forbid_benign = sum(cnt for sc, cnt in sc_counts.items() if _is_benign_helper_scorer(sc))
        if forbad != 0 or forbid_benign != 0 or pure_win != n_win or strict_win != n_win:
            raise RuntimeError(
                f'Strict Pure-AI contract violated on {ds_name}: forbad={forbad}, forbid_benign={forbid_benign}, '
                f'pure_win={pure_win}/{n_win}, strict_win={strict_win}/{n_win}'
            )

        e1 = int(summ.get('v8_exit1_packets', 0))
        e2 = int(summ.get('v8_exit2_packets', 0))
        e3 = int(summ.get('v8_exit3_packets', 0))
        res.update({
            'eefp_artifact_version': summ.get('eefp_artifact_version'),
            'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
            'ee_engine_rate': float((e1 + e2) / max(1, n_em)),
            'decoder_forward_rows_total': int(summ.get('decoder_forward_rows_total', 0)),
            'reference_updates': int(summ.get('reference_updates', 0)),
            'rollbacks': int(summ.get('rollbacks', 0)),
            'windows_total': n_win,
            'windows_pure_ai_true': pure_win,
            'windows_strict_pure_ai_true': strict_win,
            'forbidden_rule_rows': forbad,
            'forbidden_benign_helper_rows': forbid_benign,
            'scorer_counts': dict(sc_counts.most_common()),
            'throughput_pkt_s': round(n_em / max(1e-9, tm['wall_seconds']), 2),
            'peak_rss_mb': summ.get('peak_rss_mb'),
            'predictions_csv_sha256': pred_sha,
            **tm,
        })
        rep['datasets'][ds_name] = res
        shutil.rmtree(run_dir, ignore_errors=True)
        (out / f'{args.out_stem}.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
        (out / f'{args.out_stem}.md').write_text(_render_md(rep), encoding='utf-8')
        print(
            f"[PI4-PURE-AI] DONE {ds_name}: n={n_em:,} TP={res['tp']:,} FP={res['fp']:,} FN={res['fn']:,} "
            f"F1={res['f1']*100:.3f}% FPR={res['fpr']*100:.3f}% Dec={res['decoder_forward_rows_total']:,} "
            f"wall={res['wall_seconds']}s thr={res['telemetry_after'].get('throttled')}",
            flush=True,
        )
        if idx + 1 < len(ds_list) and args.cooldown_seconds > 0:
            time.sleep(args.cooldown_seconds)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
