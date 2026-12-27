# -*- coding: utf-8 -*-
"""3-tier controlled ablation on canonical V8.5.3 FP32:

  - tier1_full:           Default integrated system (must match locked V8.5.3 FP32 exact TP/FP/TN/FN)
  - tier2_pure_ai:        `--pure-ai` (0 attack-detection rules; keeps 4 benign FP-suppression helpers)
  - tier3_strict_pure_ai: `--strict-pure-ai` (0 attack rules AND 0 benign FP-suppression helpers:
                          pure GAN-VAE + AT v2 + EEFP)

Evaluated sequentially (`ort_threads=1`, `512/10s`, `--at-v2`, `--continuous-stream`) on:
  1. `exp_1_3` (194,883 packets, same-interface wlan0, 8 attacks)
  2. `t4_blind_8h` (1,237,447 packets, 8 attacks)
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
RUN_V8 = EDGE_ROOT / 'run_v8_edge.py'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'v853_pure_ai_3tier'

if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from exit_bucket_utils import EXIT_BUCKET_SCHEMA, canonical_exit_bucket

TIERS = [
    ('tier1_full', 'Legacy Rules (--legacy-attack-rules)', ['--legacy-attack-rules']),
    ('tier2_pure_ai', 'Pure-AI + 4 benign helpers (--allow-benign-helpers)', ['--allow-benign-helpers']),
    ('tier3_strict_pure_ai', '--strict-pure-ai (0 attack + 0 benign helpers)', ['--strict-pure-ai']),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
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


def _load_specs(selected: list[str]) -> list[dict]:
    all_specs = {}

    lock_e13 = json.loads((T2_ROOT / 'exp_1_3_locked' / 'LOCK.json').read_text(encoding='utf-8'))
    all_specs['exp_1_3'] = {
        'name': 'exp_1_3',
        'pcaps': [T2_ROOT / 'exp_1_3_run_logs' / 'exp_1_3_wlan0.pcap'],
        'y_true': np.fromfile(T2_ROOT / 'exp_1_3_locked' / 'packet_labels.u8', dtype=np.uint8),
        'pkt_tids': np.fromfile(T2_ROOT / 'exp_1_3_locked' / 'packet_type_ids.u8', dtype=np.uint8),
        'attack_table': list(lock_e13['attack_type_table']),
    }

    lock_t4 = json.loads((T2_ROOT / 't4_blind_8h_eval_rpi4' / 'LOCK.json').read_text(encoding='utf-8'))
    unp_t4 = EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked'
    pcaps_t4 = [
        (unp_t4 / 'pcaps' / 'benign' / e['name']) if e.get('role') == 'benign' else (unp_t4 / 'pcaps' / e['name'])
        for e in lock_t4['inputs_pcaps']
    ]
    all_specs['t4_blind_8h'] = {
        'name': 't4_blind_8h',
        'pcaps': pcaps_t4,
        'y_true': np.fromfile(unp_t4 / 'locked' / 'packet_labels.u8', dtype=np.uint8),
        'pkt_tids': np.fromfile(unp_t4 / 'locked' / 'packet_type_ids.u8', dtype=np.uint8),
        'attack_table': list(lock_t4['attack_type_table']),
    }

    return [all_specs[s] for s in selected]


def _run_and_score(spec: dict, tier_key: str, extra_flags: list[str], out_dir: Path, limit_per_file: int, keep_csv: bool) -> dict:
    run_dir = out_dir / f"_tmp_{spec['name']}_{tier_key}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    no_freeze = out_dir / '_no_freeze_marker.json'
    cmd = [
        sys.executable, str(RUN_V8),
        '--pcap', *[str(p) for p in spec['pcaps']],
        '--precision', 'fp32',
        '--ort-threads', '1',
        '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream',
        '--max-packets', '512', '--max-buffer-seconds', '10.0',
        '--freeze-marker', str(no_freeze),
        '--out', str(run_dir),
        *extra_flags,
    ]
    if limit_per_file > 0:
        cmd.extend(['--limit-per-file', str(limit_per_file)])

    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0

    summ = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    pred_csv = run_dir / 'predictions.csv'
    pred_sha = _sha256(pred_csv)

    preds, ex_list = [], []
    sc_counts = collections.Counter()
    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        i_atk = hdr.index('operational_attack')
        i_sc = hdr.index('scorer')
        for row in rdr:
            preds.append(1 if int(row[i_atk]) == 1 else 0)
            sc = row[i_sc]
            sc_counts[sc] += 1
            ex_list.append(canonical_exit_bucket(sc))

    yp_all = np.asarray(preds, dtype=np.uint8)
    ex_all = np.asarray(ex_list, dtype=np.uint8)
    n_emitted = len(yp_all)
    if limit_per_file > 0:
        yt_all = spec['y_true'][:n_emitted]
        tid_all = spec['pkt_tids'][:n_emitted]
    else:
        if n_emitted != len(spec['y_true']):
            raise RuntimeError(f"Row mismatch {spec['name']} {tier_key}: {n_emitted} != {len(spec['y_true'])}")
        yt_all = spec['y_true']
        tid_all = spec['pkt_tids']

    valid = yt_all != 255
    yt, yp, ex = yt_all[valid], yp_all[valid], ex_all[valid]
    res = _metrics(
        int(np.sum((yt == 1) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 0))),
        int(np.sum((yt == 1) & (yp == 0))),
    )
    res['total_packets'] = int(n_emitted)
    res['ignored_label_255'] = int(n_emitted - int(np.sum(valid)))

    per_exit = {}
    for b, lbl in [(0, 'exit_1'), (1, 'exit_2'), (2, 'exit_3')]:
        m = (ex == b)
        tot_b = int(np.sum(ex_all == b))
        per_exit[lbl] = {
            'total_packets_all': tot_b,
            'share_all': float(tot_b / max(1, n_emitted)),
            **_metrics(
                int(np.sum(m & (yt == 1) & (yp == 1))),
                int(np.sum(m & (yt == 0) & (yp == 1))),
                int(np.sum(m & (yt == 0) & (yp == 0))),
                int(np.sum(m & (yt == 1) & (yp == 0))),
            ),
        }
    res['per_exit_scorer'] = per_exit

    per_atk, recs = {}, []
    for idx, atype in enumerate(spec['attack_table'], start=1):
        m = valid & (yt_all == 1) & (tid_all == idx)
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        hit = int(np.sum(yp_all[m] == 1))
        r = float(hit / cnt)
        per_atk[atype] = {'total': cnt, 'detected': hit, 'recall': r}
        recs.append(r)
    res['per_attack_recall'] = per_atk
    res['macro_recall_by_attack'] = float(np.mean(recs)) if recs else None

    # Read windows.jsonl flags
    n_win, pure_win, strict_win = 0, 0, 0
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

    e1 = int(summ.get('v8_exit1_packets', 0))
    e2 = int(summ.get('v8_exit2_packets', 0))
    e3 = int(summ.get('v8_exit3_packets', 0))
    n_em = max(1, int(summ.get('packets_emitted', n_emitted)))
    res.update({
        'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
        'ee_engine_rate': float((e1 + e2) / n_em),
        'ee_scorer_rate': float(np.sum(ex_all < 2) / max(1, n_emitted)),
        'decoder_forward_rows_total': int(summ.get('decoder_forward_rows_total', 0)),
        'reference_updates': int(summ.get('reference_updates', 0)),
        'rollbacks': int(summ.get('rollbacks', 0)),
        'windows_total': n_win,
        'windows_pure_ai_true': pure_win,
        'windows_strict_pure_ai_true': strict_win,
        'scorer_counts': dict(sc_counts.most_common()),
        'wall_seconds': round(wall, 3),
        'throughput_pkt_s': round(n_emitted / max(1e-9, wall), 2),
        'peak_rss_mb': summ.get('peak_rss_mb'),
        'predictions_csv_sha256': pred_sha,
    })

    if not keep_csv:
        shutil.rmtree(run_dir, ignore_errors=True)
    return res


def _render_md(rep: dict) -> str:
    lines = [
        '# Đối Chứng 3 Bậc trên `V8.5.3 FP32` (`Full` vs `--pure-ai` vs `--strict-pure-ai`)',
        '',
        f"- **Thời điểm (UTC):** `{rep['created_at_utc']}` | **Host:** `{rep['hardware_host']}`",
        '- **Cố định:** `fp32`, `ort_threads=1`, `512/10s`, `--at-v2`, `--continuous-stream`',
        '',
        '## 1. Hiệu năng tổng thể',
        '',
        '| Dataset | Bậc | TP/FP/TN/FN | F1 | Recall | FPR | MCC | MacRec(8) | EE_eng | Decoder | Wall (s) | ΔF1 vs Full | ΔFP / ΔFN |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for ds_name, ds in rep['datasets'].items():
        for tk, tlbl, _ in TIERS:
            r = ds['tiers'][tk]
            mr = f"{r['macro_recall_by_attack']*100:.2f}%" if r['macro_recall_by_attack'] is not None else 'N/A'
            if tk == 'tier1_full':
                df1, dff = '—', '—'
            else:
                dl = ds['deltas_vs_full'][tk]
                df1 = f"{dl['delta_f1_pp']:+.3f} pp"
                dff = f"{dl['delta_fp']:+d} / {dl['delta_fn']:+d}"
            lines.append(
                f"| `{ds_name}` | `{tlbl}` | {r['tp']:,}/{r['fp']:,}/{r['tn']:,}/{r['fn']:,} "
                f"| {r['f1']*100:.3f}% | {r['recall']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} "
                f"| {mr} | {r['ee_engine_rate']*100:.2f}% | {r['decoder_forward_rows_total']:,} "
                f"| {r['wall_seconds']:.1f} | {df1} | {dff} |"
            )
    for ds_name, ds in rep['datasets'].items():
        atk_keys = sorted(ds['tiers']['tier1_full']['per_attack_recall'].keys())
        if not atk_keys:
            continue
        lines.extend([
            '',
            f'## 2. Recall theo từng loại tấn công — `{ds_name}`',
            '',
            '| Kịch bản | Gói | Full | `--pure-ai` | `--strict-pure-ai` |',
            '|---|---:|---:|---:|---:|',
        ])
        for ak in atk_keys:
            cnt = ds['tiers']['tier1_full']['per_attack_recall'][ak]['total']
            vals = [f"{ds['tiers'][tk]['per_attack_recall'][ak]['recall']*100:.3f}%" for tk, _, _ in TIERS]
            lines.append(f"| `{ak}` | {cnt:,} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--datasets', type=str, default='exp_1_3,t4_blind_8h')
    ap.add_argument('--limit-per-file', type=int, default=0)
    ap.add_argument('--keep-csv', action='store_true')
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    specs = _load_specs(ds_list)

    rep = {
        'schema': 'v853_pure_ai_3tier_v1',
        'exit_bucket_schema': EXIT_BUCKET_SCHEMA,
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'hardware_host': f'{platform.node()} ({platform.machine()})',
        'flags_fixed': '--precision fp32 --ort-threads 1 --conformal-eefp --adaptive-behavior --at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0',
        'limit_per_file': int(args.limit_per_file),
        'datasets': {},
    }

    for spec in specs:
        ds_name = spec['name']
        print(f'[3TIER] === {ds_name} ({len(spec["pcaps"])} PCAP(s)) ===', flush=True)
        tier_res = {}
        for tk, tlbl, flags in TIERS:
            print(f'[3TIER]   Running {ds_name} [{tk}]...', flush=True)
            r = _run_and_score(spec, tk, flags, out, args.limit_per_file, args.keep_csv)
            tier_res[tk] = r
            print(
                f"[3TIER]   DONE {ds_name} [{tk}]: n={r['total_packets']:,} TP={r['tp']:,} FP={r['fp']:,} TN={r['tn']:,} FN={r['fn']:,} "
                f"F1={r['f1']*100:.3f}% Rec={r['recall']*100:.3f}% FPR={r['fpr']*100:.3f}% "
                f"EE={r['ee_engine_rate']*100:.2f}% Dec={r['decoder_forward_rows_total']:,} wall={r['wall_seconds']:.1f}s",
                flush=True,
            )

        base = tier_res['tier1_full']
        deltas = {}
        for tk in ('tier2_pure_ai', 'tier3_strict_pure_ai'):
            r = tier_res[tk]
            deltas[tk] = {
                'delta_f1_pp': round((r['f1'] - base['f1']) * 100.0, 4),
                'delta_recall_pp': round((r['recall'] - base['recall']) * 100.0, 4),
                'delta_fpr_pp': round((r['fpr'] - base['fpr']) * 100.0, 4),
                'delta_fp': int(r['fp'] - base['fp']),
                'delta_fn': int(r['fn'] - base['fn']),
                'delta_decoder_rows': int(r['decoder_forward_rows_total'] - base['decoder_forward_rows_total']),
                'delta_wall_s': round(r['wall_seconds'] - base['wall_seconds'], 3),
            }
        rep['datasets'][ds_name] = {'tiers': tier_res, 'deltas_vs_full': deltas}
        (out / 'V853_PURE_AI_3TIER.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
        (out / 'V853_PURE_AI_3TIER.md').write_text(_render_md(rep), encoding='utf-8')

    print(f'[3TIER DONE] Saved {out / "V853_PURE_AI_3TIER.json"} and .md', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
