# -*- coding: utf-8 -*-
"""Standalone verifier for `T11_SHAP_CONFIRMED_ALERTS.json` (auto-fallback for bare calls)."""
import argparse
import json
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXP_ROOT.parent


def _resolve_default_report(explicit: Path) -> Path:
    if explicit is not None:
        return explicit
    cands = [
        EXP_ROOT / 'outputs' / 't11_shap_confirmed_alerts' / 'T11_SHAP_CONFIRMED_ALERTS.json',
        REPO_ROOT / 'reports' / 'receipts' / 'T11_SHAP_CONFIRMED_ALERTS.json',
    ]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f'Missing T11_SHAP_CONFIRMED_ALERTS.json; tried {[str(c) for c in cands]}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, default=None)
    args = p.parse_args()

    rep_p = _resolve_default_report(args.report)
    rep = json.loads(rep_p.read_text(encoding='utf-8'))

    assert rep['selection_filter'].startswith('operational_attack == 1')
    ov = rep['overall_1000']
    tp = rep['tp_only']
    fp = rep['fp_only']
    assert ov['samples_evaluated'] == 1000, f'Expected 1000 samples, got {ov["samples_evaluated"]}'
    assert tp['samples_evaluated'] + fp['samples_evaluated'] == 1000

    expected_ds = {'mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'}
    assert set(rep['per_dataset'].keys()) == expected_ds
    ds_sum_n = ds_sum_tp = ds_sum_fp = 0
    for dn, d in rep['per_dataset'].items():
        pop = d['population']
        smp = d['sampling']
        assert pop['tp_alerts'] + pop['fp_alerts'] == pop['labeled_alerts']
        assert pop['labeled_alerts'] + pop['unknown_alerts_excluded'] == pop['total_alerts_all']
        assert smp['n_tp_sampled'] + smp['n_fp_sampled'] == d['metrics']['samples_evaluated']
        assert smp['n_tp_sampled'] <= pop['tp_alerts']
        assert smp['n_fp_sampled'] <= pop['fp_alerts']
        assert d['tp_metrics']['samples_evaluated'] == smp['n_tp_sampled']
        assert d['fp_metrics']['samples_evaluated'] == smp['n_fp_sampled']
        ds_sum_n += d['metrics']['samples_evaluated']
        ds_sum_tp += smp['n_tp_sampled']
        ds_sum_fp += smp['n_fp_sampled']
    assert ds_sum_n == 1000 and ds_sum_tp == tp['samples_evaluated'] and ds_sum_fp == fp['samples_evaluated']

    # Verify ratio recomputation from rounded drops within rounding tolerance
    for blk in (ov, tp, fp):
        for mode in ('signed_drop', 'clamped_drop'):
            d = blk[mode]
            if abs(d['random3_drop_mean']) > 0.01:
                exp_m = d['top3_mse_drop_mean'] / d['random3_drop_mean']
                exp_s = d['top3_shap_drop_mean'] / d['random3_drop_mean']
                assert abs(d['mse_vs_random_ratio'] - exp_m) < 0.25, f'{mode} MSE ratio mismatch: {d}'
                assert abs(d['shap_vs_random_ratio'] - exp_s) < 0.25, f'{mode} SHAP ratio mismatch: {d}'

    print(
        f'[VERIFY SHAP-CONF ALL PASS] report={rep_p.name} | N=1,000 (TP={tp["samples_evaluated"]}, FP={fp["samples_evaluated"]}) | '
        f'Top3={ov["top3_feature_overlap_mean"]*100:.2f}% | Rho={ov["spearman_rank_corr_mean"]:.4f} | '
        f'Signed={ov["signed_drop"]["mse_vs_random_ratio"]}x/{ov["signed_drop"]["shap_vs_random_ratio"]}x | '
        f'Clamped={ov["clamped_drop"]["mse_vs_random_ratio"]}x/{ov["clamped_drop"]["shap_vs_random_ratio"]}x | '
        f'AttrSpeedup={ov["attribution_only_timing"]["speedup_attribution_only"]:.1f}x',
        flush=True,
    )


if __name__ == '__main__':
    main()
