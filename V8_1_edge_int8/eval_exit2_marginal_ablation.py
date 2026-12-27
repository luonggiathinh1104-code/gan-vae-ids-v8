# -*- coding: utf-8 -*-
"""Post-hoc marginal ablation of EEFP Exit 2 (`Full` vs `--disable-eefp-exit2`) on frozen V8.5.3 FP32.

Zero changes to weights, thresholds, or runtime. Separates:
  - Decision Fidelity (does Exit 2 reproduce the downstream verdict when Exit 2 is disabled?)
  - Conditional Classification Accuracy (Exit-2 FPR & Balanced Accuracy vs trivial Always-Attack)
  - 4-way Decision Tracing over `all_packets`, `eefp_exit2_subset`, and `exit2_bucket_subset`

Evaluated sequentially in the same PC session (`ort_threads=1`, `512/10s`, `--at-v2`, `--continuous-stream`):
  1. `t4_blind_8h` (1,237,447 packets)
  2. `exp_1_3` (194,883 packets)
  3. `dev_benign_80k` (80,000 benign dev packets)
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
WS_ROOT = DATN_ROOT.parent.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
RUN_V8 = EDGE_ROOT / 'run_v8_edge.py'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'exit2_marginal_ablation'

if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from exit_bucket_utils import EXIT_BUCKET_SCHEMA, canonical_exit_bucket


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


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
    n_pos = tp + fn
    n_neg = fp + tn
    return _metrics_from_counts(tp=n_pos, fp=n_neg, tn=0, fn=0)


def _read_preds_and_scorers(csv_path: Path, n_exp: int) -> tuple[np.ndarray, list[str]]:
    preds = np.empty(n_exp, dtype=np.uint8)
    scorers = [''] * n_exp
    with csv_path.open(encoding='utf-8') as f:
        rd = csv.reader(f)
        hdr = next(rd)
        i_atk = hdr.index('operational_attack')
        i_sc = hdr.index('scorer')
        n = 0
        for row in rd:
            preds[n] = int(row[i_atk])
            scorers[n] = row[i_sc]
            n += 1
    assert n == n_exp, f'Row count mismatch in {csv_path}: {n} != {n_exp}'
    return preds, scorers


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


def _run_config(pcaps: list[Path], extra_flags: list[str], run_dir: Path, no_freeze: Path) -> tuple[dict, float, str]:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [
        sys.executable, str(RUN_V8),
        '--pcap', *[str(p) for p in pcaps],
        '--precision', 'fp32',
        '--ort-threads', '1',
        '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream',
        '--max-packets', '512', '--max-buffer-seconds', '10.0',
        '--freeze-marker', str(no_freeze),
        '--out', str(run_dir),
        *extra_flags,
    ]
    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    summ = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    sha = _sha256(run_dir / 'predictions.csv')
    return summ, wall, sha


def _score_exit_summary(
    y_true: np.ndarray, preds: np.ndarray, scorers: list[str],
    summ: dict, wall: float, sha: str,
    pkt_tids: np.ndarray = None, attack_table: list = None,
) -> dict:
    valid = y_true != 255
    yt = y_true[valid]
    yp = preds[valid]
    overall = _metrics_from_counts(
        int(np.sum((yt == 1) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 0))),
        int(np.sum((yt == 1) & (yp == 0))),
    )
    ex_arr = np.fromiter((canonical_exit_bucket(s) for s in scorers), dtype=np.uint8, count=len(scorers))
    per_exit = {}
    for bi, bk in enumerate(('exit_1', 'exit_2', 'exit_3')):
        m = valid & (ex_arr == bi)
        per_exit[bk] = _metrics_from_counts(
            int(np.sum(m & (y_true == 1) & (preds == 1))),
            int(np.sum(m & (y_true == 0) & (preds == 1))),
            int(np.sum(m & (y_true == 0) & (preds == 0))),
            int(np.sum(m & (y_true == 1) & (preds == 0))),
        )
    if pkt_tids is not None and attack_table:
        recs = []
        for idx, _at in enumerate(attack_table, start=1):
            m = valid & (y_true == 1) & (pkt_tids == idx)
            if np.any(m):
                recs.append(float(np.sum(preds[m] == 1) / np.sum(m)))
        overall['macro_recall_by_attack'] = float(np.mean(recs)) if recs else None
    else:
        overall['macro_recall_by_attack'] = None

    n_em = max(1, int(summ.get('packets_emitted', len(y_true))))
    e1 = int(summ.get('v8_exit1_packets', 0))
    e2 = int(summ.get('v8_exit2_packets', 0))
    e3 = int(summ.get('v8_exit3_packets', 0))
    return {
        **overall,
        'total_packets': int(len(y_true)),
        'per_exit_scorer': per_exit,
        'engine_exits': {'exit_1': e1, 'exit_2': e2, 'exit_3': e3},
        'ee_engine_rate': float((e1 + e2) / n_em),
        'ee_scorer_rate': float(np.sum(ex_arr < 2) / max(1, len(y_true))),
        'eefp_exit2_total': int(summ.get('eefp_exit2_total', 0)),
        'eefp_exit2_normal': int(summ.get('eefp_exit2_normal', 0)),
        'eefp_exit2_attack': int(summ.get('eefp_exit2_attack', 0)),
        'decoder_forward_rows_total': int(summ.get('decoder_forward_rows_total', 0)),
        'reference_updates': int(summ.get('reference_updates', 0)),
        'rollbacks': int(summ.get('rollbacks', 0)),
        'wall_seconds': round(float(wall), 3),
        'throughput_pkt_s': round(float(n_em / max(1e-6, wall)), 2),
        'peak_rss_mb': summ.get('peak_rss_mb'),
        'predictions_csv_sha256': sha,
    }


def _load_specs() -> list[dict]:
    # 1. t4_blind_8h
    lock_t4 = json.loads((T2_ROOT / 't4_blind_8h_eval_rpi4' / 'LOCK.json').read_text(encoding='utf-8'))
    unp_t4 = EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked'
    pcaps_t4 = [
        (unp_t4 / 'pcaps' / 'benign' / e['name']) if e.get('role') == 'benign' else (unp_t4 / 'pcaps' / e['name'])
        for e in lock_t4['inputs_pcaps']
    ]
    y_t4 = np.fromfile(unp_t4 / 'locked' / 'packet_labels.u8', dtype=np.uint8)
    tid_t4 = np.fromfile(unp_t4 / 'locked' / 'packet_type_ids.u8', dtype=np.uint8)

    # 2. exp_1_3
    lock_e13 = json.loads((T2_ROOT / 'exp_1_3_locked' / 'LOCK.json').read_text(encoding='utf-8'))
    y_e13 = np.fromfile(T2_ROOT / 'exp_1_3_locked' / 'packet_labels.u8', dtype=np.uint8)
    tid_e13 = np.fromfile(T2_ROOT / 'exp_1_3_locked' / 'packet_type_ids.u8', dtype=np.uint8)
    pcap_e13 = T2_ROOT / 'exp_1_3_run_logs' / 'exp_1_3_wlan0.pcap'

    # 3. dev_benign_80k
    dev_dir = WS_ROOT / 'GAN_VAE_IDS_V8_GitHub' / 'datasets' / 'dev_unlabeled'
    pcaps_dev = [
        dev_dir / 'ids2020_normal_0_30k.pcap',
        dev_dir / 'edge_modbus_60k_75k.pcap',
        dev_dir / 'edge_temp_60k_75k.pcap',
        dev_dir / 'mqttset_benign_120k_140k.pcap',
    ]
    y_dev = np.zeros(80000, dtype=np.uint8)

    return [
        {
            'name': 't4_blind_8h', 'pcaps': pcaps_t4, 'y_true': y_t4,
            'pkt_tids': tid_t4, 'attack_table': list(lock_t4['attack_type_table']),
            'expected_full_cm': (697777, 8506, 530736, 428),
        },
        {
            'name': 'exp_1_3', 'pcaps': [pcap_e13], 'y_true': y_e13,
            'pkt_tids': tid_e13, 'attack_table': list(lock_e13['attack_type_table']),
            'expected_full_cm': (172146, 2507, 20148, 82),
        },
        {
            'name': 'dev_benign_80k', 'pcaps': pcaps_dev, 'y_true': y_dev,
            'pkt_tids': None, 'attack_table': None,
            'expected_full_cm': None,
        },
    ]


def _render_md(rep: dict) -> str:
    lines = [
        '# Ablation Hậu Nghiệm — Đóng góp biên của EEFP Exit 2 (`V8.5.3 FP32` đóng băng)',
        '',
        f"- **Thời điểm (UTC):** `{rep['created_at_utc']}` | **Host:** `{rep['hardware_host']}` | **Bucket:** `{rep['exit_bucket_schema']}`",
        '- **Cấu hình giữ cố định:** `V8.5.3 FP32`, `ort_threads=1`, `512/10s`, `--at-v2`, `--continuous-stream`. Biến duy nhất thay đổi: `--disable-eefp-exit2`.',
        '',
        '## 1. So sánh hiệu năng tổng thể (`Full` vs `--disable-eefp-exit2`)',
        '',
        '| Dataset | Cấu hình | F1 | FPR | FP | FN | EE_engine | Decoder rows | Thời gian (s) | Δs (%) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for ds_name, d in rep['datasets'].items():
        mf = d['full']
        mo = d['disable_eefp_exit2']
        dl = d['deltas']
        lines.append(
            f"| `{ds_name}` | `Full` | {mf['f1']*100:.3f}% | {mf['fpr']*100:.3f}% | {mf['fp']:,} | {mf['fn']:,} "
            f"| {mf['ee_engine_rate']*100:.2f}% | {mf['decoder_forward_rows_total']:,} | {mf['wall_seconds']:.2f} | — |"
        )
        lines.append(
            f"| `{ds_name}` | `No EEFP Exit 2` | {mo['f1']*100:.3f}% | {mo['fpr']*100:.3f}% | {mo['fp']:,} | {mo['fn']:,} "
            f"| {mo['ee_engine_rate']*100:.2f}% | {mo['decoder_forward_rows_total']:,} | {mo['wall_seconds']:.2f} | {dl['wall_saved_pct']:+.2f}% |"
        )
    lines.extend([
        '',
        '## 2. Truy vết quyết định 4 ô trên nhóm `eefp_exit2_*` (Decision Fidelity vs Classification Accuracy)',
        '',
        '| Dataset | Số gói `eefp_exit2` | Cả 2 đúng | Exit 2 sai → Tắt đúng | Exit 2 đúng → Tắt sai | Cả 2 sai | Độ trung thực (Fidelity) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    for ds_name, d in rep['datasets'].items():
        tr = d['four_way_tracing']['eefp_exit2_subset']
        lines.append(
            f"| `{ds_name}` | {tr['count']:,} | {tr['both_correct']:,} | {tr['exit2_wrong_off_right']:,} "
            f"| {tr['exit2_right_off_wrong']:,} | {tr['both_wrong']:,} | {tr['fidelity_rate']*100:.4f}% |"
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    no_freeze = out / '_no_freeze_marker.json'
    specs = _load_specs()

    datasets_out = {}
    for sp in specs:
        name = sp['name']
        y_true = sp['y_true']
        n_exp = len(y_true)
        print(f'[EXIT2-ABL] Running {name} (full vs --disable-eefp-exit2) on {n_exp:,} packets...', flush=True)

        d_full = out / f'_tmp_{name}_full'
        d_off = out / f'_tmp_{name}_off'
        s_full, w_full, sha_full = _run_config(sp['pcaps'], [], d_full, no_freeze)
        s_off, w_off, sha_off = _run_config(sp['pcaps'], ['--disable-eefp-exit2'], d_off, no_freeze)

        p_full, sc_full = _read_preds_and_scorers(d_full / 'predictions.csv', n_exp)
        p_off, sc_off = _read_preds_and_scorers(d_off / 'predictions.csv', n_exp)

        m_full = _score_exit_summary(y_true, p_full, sc_full, s_full, w_full, sha_full, sp['pkt_tids'], sp['attack_table'])
        m_off = _score_exit_summary(y_true, p_off, sc_off, s_off, w_off, sha_off, sp['pkt_tids'], sp['attack_table'])

        if sp['expected_full_cm'] is not None:
            got = (m_full['tp'], m_full['fp'], m_full['tn'], m_full['fn'])
            assert got == sp['expected_full_cm'], f'{name} full parity mismatch: {got} != {sp["expected_full_cm"]}'
        assert m_off['eefp_exit2_total'] == 0, f'{name}: disable_eefp_exit2 still emitted eefp_exit2={m_off["eefp_exit2_total"]}'

        mask_all = np.ones(n_exp, dtype=bool)
        mask_eefp2 = np.fromiter((s.startswith('eefp_exit2') for s in sc_full), dtype=bool, count=n_exp)
        mask_b2 = np.fromiter((canonical_exit_bucket(s) == 1 for s in sc_full), dtype=bool, count=n_exp)

        # Trace scorer transitions for eefp_exit2_attack & eefp_exit2_normal when Exit 2 is disabled
        trans_atk = collections.Counter()
        trans_norm = collections.Counter()
        for j in np.flatnonzero(mask_eefp2):
            if y_true[j] == 255:
                continue
            if sc_full[j] == 'eefp_exit2_attack':
                trans_atk[f'{sc_off[j]}|pred={int(p_off[j])}|y={int(y_true[j])}'] += 1
            elif sc_full[j] == 'eefp_exit2_normal':
                trans_norm[f'{sc_off[j]}|pred={int(p_off[j])}|y={int(y_true[j])}'] += 1

        e2_cm = m_full['per_exit_scorer']['exit_2']
        deltas = {
            'delta_fp_off_minus_full': int(m_off['fp'] - m_full['fp']),
            'delta_fn_off_minus_full': int(m_off['fn'] - m_full['fn']),
            'total_pred_diffs_all': int(np.sum((y_true != 255) & (p_full != p_off))),
            'delta_decoder_rows_off_minus_full': int(m_off['decoder_forward_rows_total'] - m_full['decoder_forward_rows_total']),
            'wall_delta_s_off_minus_full': round(float(w_off - w_full), 3),
            'wall_saved_pct': round(float((1.0 - w_full / max(1e-9, w_off)) * 100.0), 2),
        }
        datasets_out[name] = {
            'full': m_full,
            'disable_eefp_exit2': m_off,
            'deltas': deltas,
            'four_way_tracing': {
                'all_packets': _four_way_trace(y_true, p_full, p_off, mask_all),
                'eefp_exit2_subset': _four_way_trace(y_true, p_full, p_off, mask_eefp2),
                'exit2_bucket_subset': _four_way_trace(y_true, p_full, p_off, mask_b2),
            },
            'eefp_exit2_transitions_when_disabled': {
                'from_eefp_exit2_attack': dict(trans_atk.most_common(10)),
                'from_eefp_exit2_normal': dict(trans_norm.most_common(10)),
            },
            'exit2_bucket_always_attack_control': _always_attack_control(
                e2_cm['tp'], e2_cm['fp'], e2_cm['tn'], e2_cm['fn']
            ),
        }
        print(
            f'  [{name}] ΔFP={deltas["delta_fp_off_minus_full"]:+d} ΔFN={deltas["delta_fn_off_minus_full"]:+d} '
            f'diffs={deltas["total_pred_diffs_all"]} | wall {w_full:.2f}s vs {w_off:.2f}s ({deltas["wall_saved_pct"]:+.2f}%) '
            f'| eefp2={int(mask_eefp2.sum()):,}',
            flush=True,
        )
        shutil.rmtree(d_full, ignore_errors=True)
        shutil.rmtree(d_off, ignore_errors=True)

    # Include canonical t3_blind v2 Pi 4 Always-Attack control on Exit 2 for completeness
    t3_v2_p = EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 't3_canonical_v2' / 'RPI4_V853_BENCHMARK.json'
    t3_ctrl = None
    if t3_v2_p.is_file():
        t3_v2 = json.loads(t3_v2_p.read_text(encoding='utf-8'))
        e2_t3 = t3_v2['datasets']['t3_blind']['configs']['fp32']['per_exit_scorer']['exit_2']
        t3_ctrl = {
            'source': 'RPI4_V853_T3_CANONICAL_V2.json (fp32, exit_2)',
            'exit_2_actual': {k: e2_t3[k] for k in ('tp', 'fp', 'tn', 'fn', 'precision', 'recall', 'f1', 'fpr', 'balanced_accuracy')},
            'exit_2_always_attack_control': _always_attack_control(e2_t3['tp'], e2_t3['fp'], e2_t3['tn'], e2_t3['fn']),
        }

    report = {
        'schema': 'exit2_marginal_ablation_v1',
        'evaluation_role': 'post_hoc_ablation_on_frozen_v853_fp32',
        'exit_bucket_schema': EXIT_BUCKET_SCHEMA,
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'hardware_host': f'{platform.node()} ({platform.machine()})',
        'canonical_entry_point': 'V8_1_edge_int8/run_v8_edge.py',
        'flags_fixed': '--precision fp32 --ort-threads 1 --conformal-eefp --adaptive-behavior --at-v2 --continuous-stream --max-packets 512 --max-buffer-seconds 10.0',
        'single_changed_variable': '--disable-eefp-exit2',
        'datasets': datasets_out,
        't3_blind_fp32_exit2_control': t3_ctrl,
    }
    (out / 'EXIT2_MARGINAL_ABLATION.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out / 'EXIT2_MARGINAL_ABLATION.md').write_text(_render_md(report), encoding='utf-8')
    print(f'[EXIT2-ABL DONE] Wrote {out / "EXIT2_MARGINAL_ABLATION.json"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
