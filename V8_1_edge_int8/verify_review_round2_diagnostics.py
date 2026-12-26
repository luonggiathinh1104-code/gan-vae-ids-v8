# -*- coding: utf-8 -*-
"""Strict verification for Round-2 scientific diagnostics (`REVIEW_ROUND2_DIAGNOSTICS.json`)."""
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

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'review_round2_diagnostics'


def _default_t4_lock_dir() -> Path:
    for cand in (
        EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked',
        EDGE_ROOT.parent / 'outputs' / 't4_blind_8h_data' / 'locked',
    ):
        if (cand / 'LOCK.json').is_file():
            return cand
    return EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked'


def _check_cm(m: dict, label: str, expected_total: int = None):
    tp, fp, tn, fn = int(m['tp']), int(m['fp']), int(m['tn']), int(m['fn'])
    tot = tp + fp + tn + fn
    if expected_total is not None:
        assert tot == expected_total, f'{label}: total={tot} != {expected_total}'
    assert tot > 0, f'{label}: empty CM'
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    for k, exp in (('recall', rec), ('f1', f1), ('fpr', fpr), ('mcc', mcc)):
        if k == 'mcc' and 'mcc' not in m:
            continue
        assert abs(float(m[k]) - exp) <= 1e-5, f'{label}.{k}: {m[k]} != {exp}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--lock-dir', type=Path, default=_default_t4_lock_dir())
    args = p.parse_args()

    jp = args.out / 'REVIEW_ROUND2_DIAGNOSTICS.json'
    mp = args.out / 'REVIEW_ROUND2_DIAGNOSTICS.md'
    receipt_dir = EDGE_ROOT.parent / 'reports' / 'receipts'
    if not jp.is_file() and args.out == DEFAULT_OUT and (receipt_dir / 'REVIEW_ROUND2_DIAGNOSTICS.json').is_file():
        jp = receipt_dir / 'REVIEW_ROUND2_DIAGNOSTICS.json'
        mp = receipt_dir / 'REVIEW_ROUND2_DIAGNOSTICS.md'
    assert jp.is_file() and mp.is_file(), f'Missing diagnostic report in {args.out}'
    assert not list(args.out.rglob('predictions.csv')) if args.out.is_dir() else True, 'Leftover temporary predictions.csv found!'
    assert not (args.out / '_tmp_tol').exists(), 'Leftover _tmp_tol directory found!'
    assert not (args.out / '_tmp_npz').exists(), 'Leftover _tmp_npz directory found!'

    rep = json.loads(jp.read_text(encoding='utf-8'))
    if (args.lock_dir / 'LOCK.json').is_file():
        lock = verify_lock(args.lock_dir, None)
        n_tot = int(lock['total_packets'])
        n_flows = int(lock['total_flows'])
    else:
        lock_meta = json.loads((EDGE_ROOT.parent / 'T2_mqtt_testbed' / 't4_blind_8h_eval_rpi4' / 'LOCK.json').read_text(encoding='utf-8'))
        n_tot = int(lock_meta['total_packets'])
        n_flows = int(lock_meta['total_flows'])
    assert rep['t4_lock_verified'] is True and rep['t4_total_packets'] == n_tot

    # B1
    b1 = rep['b1_q8_fp32_exit_diagnosis']
    assert len(b1['hourly_target_reference_trace']['q8_0']) == 9
    assert len(b1['hourly_target_reference_trace']['fp32']) == 9
    fl = b1['q8_vs_fp32_flip_diagnosis']
    assert fl['net_delta_fp'] == fl['fp32_0_to_q8_1_benign_flips'] - fl['fp32_1_to_q8_0_benign_flips']
    _check_cm(b1['int8_w8a32_qat_no_eefp_t4_blind_8h'], 'b1.qat_no_eefp', n_tot)

    # B2
    b2 = rep['b2_poisoning_and_stealth']
    for k in ('AT_protected', 'AT_unprotected_wide_bounds', 'No_AT'):
        _check_cm(b2['b2a_real_pcap_high_rate'][k]['overall'], f'b2a.{k}')
    clamp = b2['b2a_direct_anti_ratchet_clamp_stress']
    assert len(clamp['inflation_1_6x_per_step']) == 8
    assert clamp['inflation_1_6x_per_step'][-1]['protected_ratio_vs_anchor'] < clamp['inflation_1_6x_per_step'][-1]['unprotected_ratio_vs_anchor']
    assert clamp['collapse_0_7x_per_step'][-1]['protected_ratio_vs_anchor'] > clamp['collapse_0_7x_per_step'][-1]['unprotected_ratio_vs_anchor']
    assert len(b2['b2b_v853_at_v2_stealth_single_ip']) >= 4

    # B3
    b3 = rep['b3_pre_guard_auc_audit']
    for k in ('v852_t3_q8_0_observe_pre_guard', 'v852_t3_fp32_observe_pre_guard', 'v853_q8_0_observe_pre_guard',
              'v852_t3_q8_0_post_guard', 'v852_t3_fp32_post_guard'):
        assert 0.0 <= b3[k]['pr_auc'] <= 1.0 and 0.0 <= b3[k]['roc_auc'] <= 1.0

    # B4
    b4 = rep['b4_t3_labels_and_exp12b_tol']
    assert b4['b4a_t3_blind_label_audit']['delta_benign_to_attack'] == 26480
    assert len(b4['b4b_exp_1_2b_time_tolerance_sweep']) == 4
    for tk, tm in b4['b4b_exp_1_2b_time_tolerance_sweep'].items():
        _check_cm(tm, f'b4b.{tk}')

    # B5
    b5 = rep['b5_soc_flow_agg_and_bootstrap']
    assert b5['flow_vs_session_reconciliation']['lock_5tuple_flows'] == n_flows
    for vn in ('v852_t3_q8_0', 'v852_t3_fp32', 'v853_q8_0'):
        for rn, rm in b5['soc_aggregation_5tuple_flows'][vn]['rules'].items():
            _check_cm(rm, f'b5.5t.{vn}.{rn}', n_flows)
    assert len(b5['block_bootstrap_95_ci']) >= 4

    # B6
    b6 = rep['b6_t11_ari_and_fidelity']
    assert b6['gothx_v1']['num_clusters'] > 0
    assert abs(b6['shap_fidelity_formula']['feature_explainer_ratio'] - 16.13) <= 0.05

    print(f'[VERIFY REVIEW ROUND 2 DIAGNOSTICS ALL PASS] t4={n_tot:,} | delta_FP={fl["net_delta_fp"]:+,} | tol_sweep=4 | soc_rules=5x3 | 0 leftover temp files', flush=True)


if __name__ == '__main__':
    main()
