# -*- coding: utf-8 -*-
"""Strict verification for factorial scientific-control outputs (`SCIENTIFIC_CONTROLS_REPORT.json`)."""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
T2_ROOT = EDGE_ROOT.parent / 'T2_mqtt_testbed'
if str(T2_ROOT) not in sys.path:
    sys.path.insert(0, str(T2_ROOT))

from evaluate_t2_locked import verify_lock

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'scientific_controls_eval'
def _default_lock_dir() -> Path:
    for cand in (
        EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked',
        EDGE_ROOT.parent / 'outputs' / 't4_blind_8h_data' / 'locked',
        EDGE_ROOT / 'outputs' / 't4_blind_8h_data' / 'locked',
    ):
        if (cand / 'LOCK.json').is_file():
            return cand
    return EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked'


DEFAULT_LOCK = _default_lock_dir()


def _check_cm(m: dict, expected_n: int, label: str):
    tp, fp, tn, fn = m['tp'], m['fp'], m['tn'], m['fn']
    for k, v in (('tp', tp), ('fp', fp), ('tn', tn), ('fn', fn)):
        assert isinstance(v, int) and v >= 0, f'{label}.{k} invalid: {v}'
    assert tp + fp + tn + fn == expected_n, f'{label}: sum={tp+fp+tn+fn} != {expected_n}'
    rec = tp / (tp + fn)
    tnr = tn / (tn + fp)
    f1 = (2.0 * tp) / (2 * tp + fp + fn)
    fpr = fp / (fp + tn)
    bal = 0.5 * (rec + tnr)
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    for k, exp in (('recall', rec), ('f1', f1), ('fpr', fpr), ('balanced_accuracy', bal), ('mcc', mcc)):
        assert abs(float(m[k]) - exp) <= 1e-6, f'{label}.{k}: {m[k]} != {exp}'
    if 'per_attack' in m:
        assert len(m['per_attack']) == 8, f'{label}: expected 8 attack types'
        assert sum(v['total'] for v in m['per_attack'].values()) == tp + fn
        assert sum(v['tp'] for v in m['per_attack'].values()) == tp
        macro = sum(v['recall'] for v in m['per_attack'].values()) / 8.0
        assert abs(float(m['macro_recall_8']) - macro) <= 1e-6


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--lock-dir', type=Path, default=DEFAULT_LOCK)
    args = p.parse_args()

    jp = args.out / 'SCIENTIFIC_CONTROLS_REPORT.json'
    mp = args.out / 'SCIENTIFIC_CONTROLS_REPORT.md'
    receipt_dir = EDGE_ROOT.parent / 'reports' / 'receipts'
    if not jp.is_file() and args.out == DEFAULT_OUT:
        for cand_name in ('SCIENTIFIC_CONTROLS_REPORT_v2', 'SCIENTIFIC_CONTROLS_REPORT'):
            if (receipt_dir / f'{cand_name}.json').is_file() and (receipt_dir / f'{cand_name}.md').is_file():
                jp = receipt_dir / f'{cand_name}.json'
                mp = receipt_dir / f'{cand_name}.md'
                break
    assert jp.is_file() and mp.is_file(), f'Missing report files in {args.out}'
    assert not list(args.out.rglob('predictions.csv')) if args.out.is_dir() else True, 'Leftover temporary predictions.csv found!'

    if (args.lock_dir / 'LOCK.json').is_file():
        lock = verify_lock(args.lock_dir, None)
    else:
        lock = json.loads((EDGE_ROOT.parent / 'T2_mqtt_testbed' / 't4_blind_8h_eval_rpi4' / 'LOCK.json').read_text(encoding='utf-8'))
    n_tot = int(lock['total_packets'])
    rep = json.loads(jp.read_text(encoding='utf-8'))
    assert rep['lock_verified'] is True and rep['total_packets'] == n_tot
    assert len(rep['control_a_rows']) == 4
    for lbl, r in rep['control_a_rows']:
        _check_cm(r, n_tot, f"ctrl_a.{lbl}.{r['session_mode']}")
    has_routed = False
    for mname in ('ae_q8_0', 'vae_q8_0'):
        md = rep['control_b']['models'][mname]
        modes = ['static_1000_30s', 'protocol_cohort_at_observe', 'protocol_cohort_at_plus_guard']
        if 'protocol_routed_cohort_at_observe' in md or 'protocol_routed_cohort_at_plus_guard' in md:
            modes.extend(['protocol_routed_cohort_at_observe', 'protocol_routed_cohort_at_plus_guard'])
            has_routed = True
        for mode in modes:
            _check_cm(md[mode], n_tot, f'ctrl_b.{mname}.{mode}')

    n_b_rows = 10 if has_routed else 6
    print(f'[VERIFY SCIENTIFIC CONTROLS ALL PASS] t4_blind_8h={n_tot:,} pkts | ctrl_a=4 rows | ctrl_b={n_b_rows} rows | routed={has_routed} | 0 leftover predictions.csv', flush=True)


if __name__ == '__main__':
    main()
