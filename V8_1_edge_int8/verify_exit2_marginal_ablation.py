# -*- coding: utf-8 -*-
"""Deterministic verifier for post-hoc Exit-2 marginal ablation (bare GitHub fallback)."""
import argparse
import json
import math
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _resolve() -> Path:
    p1 = EDGE_ROOT / 'outputs' / 'exit2_marginal_ablation' / 'EXIT2_MARGINAL_ABLATION.json'
    if p1.is_file():
        return p1
    p2 = REPO_ROOT / 'reports' / 'receipts' / 'EXIT2_MARGINAL_ABLATION.json'
    if p2.is_file():
        return p2
    raise FileNotFoundError(f'Missing Exit-2 ablation receipt at {p1} or {p2}')


def _check_cm(m: dict, label: str):
    tp, fp, tn, fn = int(m['tp']), int(m['fp']), int(m['tn']), int(m['fn'])
    assert tp + fp + tn + fn == int(m['scored_packets']), f'{label}: CM sum mismatch'
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    assert abs(f1 - m['f1']) < 1e-6, f'{label}: F1 mismatch'
    assert abs(fpr - m['fpr']) < 1e-6, f'{label}: FPR mismatch'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', type=Path, default=None)
    args = ap.parse_args()

    jp = args.json or _resolve()
    rep = json.loads(jp.read_text(encoding='utf-8'))
    assert rep['schema'] == 'exit2_marginal_ablation_v1'
    assert rep['exit_bucket_schema'] == 'canonical_v1'
    assert rep['single_changed_variable'] == '--disable-eefp-exit2'

    ds = rep['datasets']
    for name in ('t4_blind_8h', 'exp_1_3', 'dev_benign_80k'):
        d = ds[name]
        _check_cm(d['full'], f'{name}:full')
        _check_cm(d['disable_eefp_exit2'], f'{name}:off')
        assert d['disable_eefp_exit2']['eefp_exit2_total'] == 0
        for sub_name, tr in d['four_way_tracing'].items():
            s = tr['both_correct'] + tr['exit2_wrong_off_right'] + tr['exit2_right_off_wrong'] + tr['both_wrong']
            assert s == tr['count'], f'{name}:{sub_name}: 4-way sum != count'
            assert math.isfinite(tr['fidelity_rate']) and 0.0 <= tr['fidelity_rate'] <= 1.0
        assert d['deltas']['delta_fp_off_minus_full'] == d['disable_eefp_exit2']['fp'] - d['full']['fp']
        assert d['deltas']['delta_fn_off_minus_full'] == d['disable_eefp_exit2']['fn'] - d['full']['fn']

    # Exact parity guards for frozen V8.5.3 FP32 full
    t4f = ds['t4_blind_8h']['full']
    assert (t4f['tp'], t4f['fp'], t4f['tn'], t4f['fn']) == (697777, 8506, 530736, 428)
    e13f = ds['exp_1_3']['full']
    assert (e13f['tp'], e13f['fp'], e13f['tn'], e13f['fn']) == (172146, 2507, 20148, 82)
    t3c = rep['t3_blind_fp32_exit2_control']
    assert t3c is not None and abs(t3c['exit_2_actual']['balanced_accuracy'] - 0.681416) < 1e-4

    print(
        f"[VERIFY EXIT2-ABL ALL PASS] "
        f"t4 ΔFP={ds['t4_blind_8h']['deltas']['delta_fp_off_minus_full']:+d} ΔFN={ds['t4_blind_8h']['deltas']['delta_fn_off_minus_full']:+d} "
        f"fid={ds['t4_blind_8h']['four_way_tracing']['eefp_exit2_subset']['fidelity_rate']*100:.4f}% | "
        f"exp13 ΔFP={ds['exp_1_3']['deltas']['delta_fp_off_minus_full']:+d} ΔFN={ds['exp_1_3']['deltas']['delta_fn_off_minus_full']:+d} "
        f"fid={ds['exp_1_3']['four_way_tracing']['eefp_exit2_subset']['fidelity_rate']*100:.4f}% | "
        f"dev80k diffs={ds['dev_benign_80k']['deltas']['total_pred_diffs_all']}"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
