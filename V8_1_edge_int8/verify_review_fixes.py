# -*- coding: utf-8 -*-
"""Deterministic verification script for review_fixes_experiments.py outputs."""
import argparse
import json
import math
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent
DEFAULT_JSON = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json'
RECEIPT_JSON = REPO_ROOT / 'reports' / 'receipts' / 'REVIEW_FIXES_RESULTS.json'


def _check_cm(m: dict, name: str):
    tp, fp, tn, fn = int(m['tp']), int(m['fp']), int(m['tn']), int(m['fn'])
    assert tp + fp + tn + fn == int(m['evaluated_packets']), f'{name}: CM sum mismatch'
    exp_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    exp_fpr = (fp / (fp + tn)) if (fp + tn) else 0.0
    exp_rec = (tp / (tp + fn)) if (tp + fn) else 0.0
    exp_tnr = (tn / (tn + fp)) if (tn + fp) else 0.0
    exp_bal = 0.5 * (exp_rec + exp_tnr)
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    exp_mcc = ((tp * tn - fp * fn) / d) if d > 0 else 0.0
    assert math.isclose(m['f1'], exp_f1, abs_tol=1e-9), f'{name}: F1 mismatch'
    assert math.isclose(m['fpr'], exp_fpr, abs_tol=1e-9), f'{name}: FPR mismatch'
    assert math.isclose(m['balanced_accuracy'], exp_bal, abs_tol=1e-9), f'{name}: BalAcc mismatch'
    assert math.isclose(m['mcc'], exp_mcc, abs_tol=1e-9), f'{name}: MCC mismatch'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json', type=Path, default=DEFAULT_JSON)
    args = p.parse_args()

    jp = args.json.resolve()
    if not jp.is_file() and args.json == DEFAULT_JSON and RECEIPT_JSON.is_file():
        jp = RECEIPT_JSON.resolve()
    assert jp.is_file(), f'Missing {jp}'
    doc = json.loads(jp.read_text(encoding='utf-8'))

    # 1. t4_blind_8h ablation
    abl = doc['t4_blind_8h_ablation']
    for ck in ('t3_conformal_q8_0', 't3_conformal_fp32', 'v85_supervised_q8_0', 'no_eefp_q8_0', 'no_at_q8_0'):
        assert ck in abl, f'Missing config {ck}'
        _check_cm(abl[ck], f't4/{ck}')
        assert 'per_exit' in abl[ck], f'Missing per_exit in {ck}'
        assert 'bootstrap_95_ci' in abl[ck], f'Missing bootstrap_95_ci in {ck}'

    # 2. McNemar
    for mk, mv in doc['t4_blind_8h_mcnemar'].items():
        assert 0.0 <= mv['p_exact_two_sided'] <= 1.0, f'Invalid McNemar p for {mk}'

    # 3. 4DS ablation
    fds = doc['four_ds_ablation']
    for ds in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        assert ds in fds, f'Missing 4DS {ds}'
        for ck in ('t3_conformal_q8_0', 'no_eefp_q8_0', 'no_at_q8_0'):
            _check_cm(fds[ds][ck], f'{ds}/{ck}')

    # 4. Neural micro-benchmark
    nb = doc['neural_micro_benchmark']
    for prec in ('fp32', 'int8_ptq_mixed'):
        assert nb[prec]['all_5_nets_pkt_s_median'] > 0

    # 5. Feature audit & peak flood rates
    fa = doc['feature_loopback_audit']
    assert fa['n_features'] == 71
    assert fa['direct_ip_ttl_iface_iat_features'] == [], f'Unexpected leakage features: {fa["direct_ip_ttl_iface_iat_features"]}'
    assert len(doc['peak_flood_rates_t4_blind_8h']['per_attack']) == 8

    # 6. Serfling vs 128
    sv = doc['serfling_vs_128_t4_blind_8h']
    _check_cm(sv['serfling_157'], 'serfling_157')
    _check_cm(sv['fixed_128'], 'fixed_128')

    # 7. Unconstrained rolling-q99 baselines
    ur = doc.get('unconstrained_rolling_q99_t4_blind_8h', {})
    if not ur.get('skipped'):
        for mn in ('ae_q8_0_unconstrained_q99', 'vae_q8_0_unconstrained_q99', 'oc_svm_unconstrained_q99', 'isolation_forest_unconstrained_q99'):
            assert mn in ur, f'Missing {mn}'
            _check_cm(ur[mn], mn)

    print(f'[VERIFY REVIEW-FIXES ALL PASS] {jp.name} | t4_pkts={doc["t4_total_packets"]:,} | configs=5 | 4ds=4 | attacks=8', flush=True)


if __name__ == '__main__':
    main()
