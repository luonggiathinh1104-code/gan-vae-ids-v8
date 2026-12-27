# -*- coding: utf-8 -*-
"""Full canonical suite for DEFAULT Pure-AI V8.5.3 FP32 (0 attack-detection rules).

Executes the default `run_v8_edge.py` (NO --legacy-attack-rules flag!) with
`--precision fp32 --ort-threads 1 --conformal-eefp --adaptive-behavior --at-v2
--continuous-stream --max-packets 512 --max-buffer-seconds 10.0` across:
  - 4DS (`mqtt_ids2020_260k`, `gothx_v1`, `mqttset`, `edge` = 1,243,801 passes)
  - `exp_1_1b` (13,012 benign LAN, locked)
  - `exp_1_2b` (178,835 interleaved LAN, locked)
  - `exp_1_3` (194,883 same-interface wlan0, locked)
  - Cross-references `t4_blind_8h` (1,237,447 pkts) from `outputs/v853_pure_ai_3tier/V853_PURE_AI_3TIER.json`.
"""
import argparse
import collections
import concurrent.futures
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
DATN = EDGE_ROOT.parent
T2_ROOT = DATN / 'T2_mqtt_testbed'
RUN_V8 = EDGE_ROOT / 'run_v8_edge.py'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'v853_pure_ai_full_suite'
THREE_TIER_JSON = EDGE_ROOT / 'outputs' / 'v853_pure_ai_3tier' / 'V853_PURE_AI_3TIER.json'

if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from t4_feature_extract import load_4ds_specs
from exit_bucket_utils import EXIT_BUCKET_SCHEMA, canonical_exit_bucket

FORBIDDEN_ATTACK_RULE_SCORERS = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}
BENIGN_HELPER_EXACT = {'session_quality_packet_control', 'empty_push_source', 'rtp_prior_reference'}
BASE_FLAGS = [
    '--precision', 'fp32',
    '--ort-threads', '1',
    '--conformal-eefp',
    '--adaptive-behavior',
    '--at-v2',
    '--continuous-stream',
    '--max-packets', '512',
    '--max-buffer-seconds', '10.0',
]


def _is_benign_helper_scorer(sc: str) -> bool:
    return sc in BENIGN_HELPER_EXACT or (sc.startswith('benign_') and sc.endswith('_profile'))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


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


def _run_job(name: str, pcaps: list[Path], y_true: np.ndarray, pkt_tids: np.ndarray,
             attack_table: list, run_dir: Path, no_freeze: Path, limit_per_file: int = 0,
             strict_pure_ai: bool = False) -> dict:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [
        sys.executable, str(RUN_V8),
        '--pcap', *[str(p) for p in pcaps],
        *BASE_FLAGS,
        '--freeze-marker', str(no_freeze),
        '--out', str(run_dir),
    ]
    if strict_pure_ai:
        cmd.append('--strict-pure-ai')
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
        yt_all = y_true[:n_emitted]
        tid_all = pkt_tids[:n_emitted] if pkt_tids is not None else None
    else:
        if n_emitted != len(y_true):
            raise RuntimeError(f'Row mismatch in {name}: {n_emitted} != {len(y_true)}')
        yt_all = y_true
        tid_all = pkt_tids

    valid = yt_all != 255
    yt, yp, ex = yt_all[valid], yp_all[valid], ex_all[valid]
    out = _metrics(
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
            **_metrics(
                int(np.sum(m & (yt == 1) & (yp == 1))),
                int(np.sum(m & (yt == 0) & (yp == 1))),
                int(np.sum(m & (yt == 0) & (yp == 0))),
                int(np.sum(m & (yt == 1) & (yp == 0))),
            ),
        }
    out['per_exit_scorer'] = per_exit

    if tid_all is not None and attack_table:
        per_atk, recs = {}, []
        for idx, atype in enumerate(attack_table, start=1):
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

    forbad = sum(sc_counts.get(s, 0) for s in FORBIDDEN_ATTACK_RULE_SCORERS)
    if forbad != 0:
        raise RuntimeError(f'Forbidden attack-rule scorer rows found in default Pure-AI {name}: {forbad}')
    if pure_win != n_win or n_win == 0:
        raise RuntimeError(f'pure_ai window flag mismatch in {name}: {pure_win}/{n_win}')
    forbid_benign = sum(cnt for sc, cnt in sc_counts.items() if _is_benign_helper_scorer(sc))
    if strict_pure_ai:
        if strict_win != n_win or n_win == 0:
            raise RuntimeError(f'strict_pure_ai window flag mismatch in {name}: {strict_win}/{n_win}')
        if forbid_benign != 0:
            raise RuntimeError(f'Forbidden benign-helper scorer rows found in Strict Pure-AI {name}: {forbid_benign}')

    e1 = int(summ.get('v8_exit1_packets', 0))
    e2 = int(summ.get('v8_exit2_packets', 0))
    e3 = int(summ.get('v8_exit3_packets', 0))
    n_em = max(1, int(summ.get('packets_emitted', n_emitted)))
    out.update({
        'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
        'ee_engine_rate': float((e1 + e2) / n_em),
        'ee_scorer_rate': float(np.sum(ex_all < 2) / max(1, n_emitted)),
        'decoder_forward_rows_total': int(summ.get('decoder_forward_rows_total', 0)),
        'reference_updates': int(summ.get('reference_updates', 0)),
        'rollbacks': int(summ.get('rollbacks', 0)),
        'windows_total': n_win,
        'windows_pure_ai_true': pure_win,
        'windows_strict_pure_ai_true': strict_win,
        'forbidden_rule_rows': forbad,
        'forbidden_benign_helper_rows': forbid_benign,
        'scorer_counts': dict(sc_counts.most_common()),
        'wall_seconds': round(wall, 3),
        'throughput_pkt_s': round(n_emitted / max(1e-9, wall), 2),
        'peak_rss_mb': summ.get('peak_rss_mb'),
        'predictions_csv_sha256': pred_sha,
    })
    shutil.rmtree(run_dir, ignore_errors=True)
    return out


def _pool(ds_map: dict) -> dict:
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
    m = _metrics(tp, fp, tn, fn)
    m.update({
        'total_packets': int(tot),
        'decoder_forward_rows_total': int(dec),
        'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
        'ee_engine_rate': float((e1 + e2) / max(1, tot)),
        'ee_scorer_rate': float((se1 + se2) / max(1, tot)),
    })
    return m


def _build_deltas(strict_rep: dict, base_rep: dict) -> dict:
    deltas = {}
    pairs = []
    for dk in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        if dk in strict_rep['four_ds']['per_dataset'] and dk in base_rep['four_ds']['per_dataset']:
            pairs.append((dk, strict_rep['four_ds']['per_dataset'][dk], base_rep['four_ds']['per_dataset'][dk], True))
    pairs.append(('4ds_pooled', strict_rep['four_ds']['pooled'], base_rep['four_ds']['pooled'], False))
    for lk in ('exp_1_1b', 'exp_1_2b', 'exp_1_3', 't4_blind_8h'):
        if lk in strict_rep['lan_suites'] and lk in base_rep['lan_suites']:
            pairs.append((lk, strict_rep['lan_suites'][lk], base_rep['lan_suites'][lk], True))
    for name, s, b, has_sha in pairs:
        entry = {
            'delta_fp': int(s['fp'] - b['fp']),
            'delta_fn': int(s['fn'] - b['fn']),
            'delta_f1_pp': round((s['f1'] - b['f1']) * 100.0, 4),
            'delta_fpr_pp': round((s['fpr'] - b['fpr']) * 100.0, 4),
            'delta_decoder_rows': int(s['decoder_forward_rows_total'] - b['decoder_forward_rows_total']),
        }
        if has_sha:
            entry['sha256_identical'] = (s.get('predictions_csv_sha256') == b.get('predictions_csv_sha256'))
            b_helpers = {sc: int(cnt) for sc, cnt in b.get('scorer_counts', {}).items() if _is_benign_helper_scorer(sc) and cnt > 0}
            entry['base_benign_helper_triggers'] = b_helpers
        deltas[name] = entry
    return deltas


def _render_md(rep: dict) -> str:
    is_strict = (rep.get('mode') == 'strict_pure_ai_zero_attack_rules_zero_benign_helpers')
    title = (
        '# Bộ Kết Quả `V8.5.3 FP32 Strict Pure-AI` (`0` Luật Tấn Công + `0` Nhánh Phụ Giảm Báo Giả)'
        if is_strict else
        '# Bộ Kết Quả Chính Thức `V8.5.3 FP32 Pure-AI` (Mặc Định Mới — `0` Luật Phát Hiện Tấn Công)'
    )
    cmd_note = (
        '- **Lệnh:** `run_v8_edge.py --precision fp32 --ort-threads 1 --conformal-eefp --adaptive-behavior --at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0 --strict-pure-ai`'
        if is_strict else
        '- **Lệnh mặc định:** `run_v8_edge.py --precision fp32 --ort-threads 1 --conformal-eefp --adaptive-behavior --at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0` *(KHÔNG dùng `--legacy-attack-rules`)*'
    )
    lines = [
        title,
        '',
        f"- **Thời điểm (UTC):** `{rep['created_at_utc']}` | **Host:** `{rep['hardware_host']}`",
        cmd_note,
        '',
        '## 1. Bảng 4DS (`1,243,801` lượt xử lý)',
        '',
        '| Dataset | TP | FP | TN | FN | F1 | Recall | FPR | MCC | EE_eng | Decoder |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for dk in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        r = rep['four_ds']['per_dataset'][dk]
        lines.append(
            f"| `{dk}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
            f"| {r['f1']*100:.3f}% | {r['recall']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} "
            f"| {r['ee_engine_rate']*100:.2f}% | {r['decoder_forward_rows_total']:,} |"
        )
    p = rep['four_ds']['pooled']
    lines.append(
        f"| **POOLED** | **{p['tp']:,}** | **{p['fp']:,}** | **{p['tn']:,}** | **{p['fn']:,}** "
        f"| **{p['f1']*100:.3f}%** | **{p['recall']*100:.3f}%** | **{p['fpr']*100:.3f}%** | **{p['mcc']:.4f}** "
        f"| **{p['ee_engine_rate']*100:.2f}%** | **{p['decoder_forward_rows_total']:,}** |"
    )
    lines.extend([
        '',
        '## 2. Bộ LAN Testbed (`Exp 1.1b`, `Exp 1.2b`, `Exp 1.3`, `t4_blind_8h`)',
        '',
        '| Dataset | TP | FP | TN | FN | F1 | Recall | FPR | MCC | MacRec(8) | EE_eng | Decoder |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for name in ('exp_1_1b', 'exp_1_2b', 'exp_1_3', 't4_blind_8h'):
        if name not in rep['lan_suites']:
            continue
        r = rep['lan_suites'][name]
        f1s = f"{r['f1']*100:.3f}%" if (r['tp'] + r['fn']) > 0 else 'N/A (benign)'
        recs = f"{r['recall']*100:.3f}%" if (r['tp'] + r['fn']) > 0 else 'N/A'
        mccs = f"{r['mcc']:.4f}" if (r['tp'] + r['fn']) > 0 else 'N/A'
        mrs = f"{r['macro_recall_by_attack']*100:.2f}%" if r.get('macro_recall_by_attack') is not None else 'N/A'
        lines.append(
            f"| `{name}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
            f"| {f1s} | {recs} | {r['fpr']*100:.3f}% | {mccs} | {mrs} "
            f"| {r['ee_engine_rate']*100:.2f}% | {r['decoder_forward_rows_total']:,} |"
        )
    deltas = rep.get('delta_vs_default_pure_ai')
    if deltas:
        lines.extend([
            '',
            '## 3. So sánh `Strict Pure-AI` vs Mặc định `Pure-AI` (4 nhánh phụ giảm báo giả)',
            '',
            '| Dataset | ΔFP | ΔFN | ΔF1 (pp) | ΔFPR (pp) | ΔDecoder | SHA khớp | Nhánh phụ đã kích hoạt ở `Pure-AI` |',
            '|---|---:|---:|---:|---:|---:|:---:|---|',
        ])
        for nm, d in deltas.items():
            sha_s = '—' if 'sha256_identical' not in d else ('YES' if d['sha256_identical'] else 'NO')
            bh = d.get('base_benign_helper_triggers')
            bh_s = '—' if bh is None else (', '.join(f'`{k}`:{v:,}' for k, v in sorted(bh.items())) if bh else '0')
            lines.append(
                f"| `{nm}` | {d['delta_fp']:+,} | {d['delta_fn']:+,} | {d['delta_f1_pp']:+.4f} "
                f"| {d['delta_fpr_pp']:+.4f} | {d['delta_decoder_rows']:+,} | {sha_s} | {bh_s} |"
            )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit-per-file', type=int, default=0)
    ap.add_argument('--strict-pure-ai', action='store_true', default=False)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    no_freeze = out / '_no_freeze_marker.json'

    specs_4ds = load_4ds_specs()
    jobs = []
    for sp in specs_4ds:
        jobs.append(('4ds', sp['name'], [Path(p) for p in sp['pcaps']], np.asarray(sp['y_u8'], dtype=np.uint8), None, None))

    for name, lock_sub, pcap_p in [
        ('exp_1_1b', 'exp_1_1b_lan_benign_blind_locked', T2_ROOT / 'exp_1_1b_1_2b_pcaps' / 'lan_benign_blind_v2.pcap'),
        ('exp_1_2b', 'exp_1_2b_interleaved_blind_locked', T2_ROOT / 'exp_1_1b_1_2b_pcaps' / 'interleaved_blind_v2.pcap'),
        ('exp_1_3', 'exp_1_3_locked', T2_ROOT / 'exp_1_3_run_logs' / 'exp_1_3_wlan0.pcap'),
    ]:
        ld = T2_ROOT / lock_sub
        lock = json.loads((ld / 'LOCK.json').read_text(encoding='utf-8'))
        jobs.append((
            'lan', name, [pcap_p],
            np.fromfile(ld / 'packet_labels.u8', dtype=np.uint8),
            np.fromfile(ld / 'packet_type_ids.u8', dtype=np.uint8),
            list(lock.get('attack_type_table', [])),
        ))

    four_ds_map, lan_map = {}, {}
    tag = 'STRICT PURE-AI SUITE' if args.strict_pure_ai else 'PURE-AI SUITE'
    print(f'[{tag}] Running {len(jobs)} jobs with workers={args.workers}...', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {
            ex.submit(
                _run_job, j[1], j[2], j[3], j[4], j[5],
                out / f'_tmp_{j[0]}_{j[1]}', no_freeze, args.limit_per_file, args.strict_pure_ai,
            ): (j[0], j[1])
            for j in jobs
        }
        for fut in concurrent.futures.as_completed(futs):
            grp, nm = futs[fut]
            res = fut.result()
            if grp == '4ds':
                four_ds_map[nm] = res
            else:
                lan_map[nm] = res
            print(
                f"[{tag}] DONE {grp}/{nm}: n={res['total_packets']:,} TP={res['tp']:,} FP={res['fp']:,} "
                f"FN={res['fn']:,} F1={res['f1']*100:.3f}% FPR={res['fpr']*100:.3f}% "
                f"EE={res['ee_engine_rate']*100:.2f}% Dec={res['decoder_forward_rows_total']:,} sha={res['predictions_csv_sha256'][:12]}",
                flush=True,
            )

    if args.limit_per_file == 0 and THREE_TIER_JSON.is_file():
        tt = json.loads(THREE_TIER_JSON.read_text(encoding='utf-8'))
        tier_key = 'tier3_strict_pure_ai' if args.strict_pure_ai else 'tier2_pure_ai'
        lan_map['t4_blind_8h'] = tt['datasets']['t4_blind_8h']['tiers'][tier_key]
        lan_map['t4_blind_8h_source'] = f'V853_PURE_AI_3TIER.json ({tier_key})'

    mode_str = 'strict_pure_ai_zero_attack_rules_zero_benign_helpers' if args.strict_pure_ai else 'default_pure_ai_zero_attack_rules'
    flags_list = BASE_FLAGS + (['--strict-pure-ai'] if args.strict_pure_ai else [])
    rep = {
        'schema': 'v853_pure_ai_full_suite_v1',
        'exit_bucket_schema': EXIT_BUCKET_SCHEMA,
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'hardware_host': f'{platform.node()} ({platform.machine()})',
        'mode': mode_str,
        'flags_fixed': ' '.join(flags_list),
        'workers': int(args.workers),
        'limit_per_file': int(args.limit_per_file),
        'four_ds': {
            'per_dataset': four_ds_map,
            'pooled': _pool(four_ds_map),
        },
        'lan_suites': {k: v for k, v in lan_map.items() if isinstance(v, dict)},
    }
    base_json_path = DEFAULT_OUT / 'V853_PURE_AI_FULL_SUITE.json'
    if args.strict_pure_ai and args.limit_per_file == 0 and base_json_path.is_file():
        base_rep = json.loads(base_json_path.read_text(encoding='utf-8'))
        rep['delta_vs_default_pure_ai'] = _build_deltas(rep, base_rep)
    stem = 'V853_STRICT_PURE_AI_FULL_SUITE' if args.strict_pure_ai else 'V853_PURE_AI_FULL_SUITE'
    (out / f'{stem}.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / f'{stem}.md').write_text(_render_md(rep), encoding='utf-8')
    print(f'[{tag} DONE] Saved {out / f"{stem}.json"} and .md', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
