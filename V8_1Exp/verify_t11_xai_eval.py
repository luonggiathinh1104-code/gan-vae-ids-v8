# -*- coding: utf-8 -*-
"""Legacy verification contract for T11 acceptable-set match & high-MSE prefix SHAP receipt.

NOTE: Kept strictly to verify the untouched historical `T11_XAI_EVAL_4DS_SHAP.json` artifact.
`family_accuracy_pct` in that legacy JSON actually measures `acceptable_set_match` (not
single-class attack-family accuracy). For runtime-vector SHAP on 1,000 confirmed IDS alerts
with exact `T6` parity, run `verify_t11_shap_confirmed_alerts.py`.
"""
import json
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent


def main() -> int:
    out_dir = EXP_ROOT / 'outputs' / 't11_xai_eval'
    j = out_dir / 'T11_XAI_EVAL_4DS_SHAP.json'
    m = out_dir / 'T11_XAI_EVAL_4DS_SHAP.md'
    assert j.is_file() and m.is_file()
    doc = json.loads(j.read_text(encoding='utf-8'))
    assert doc['zero_day_claim'] is False
    assert doc['attack_labels_used_in_xai'] is False
    assert doc['shap_comparison_1000']['samples_evaluated'] >= 900
    assert doc['interleaved_timing_5x']['repeats'] >= 5
    for ds_name, r in doc['per_dataset'].items():
        assert r['family_accuracy_pct'] >= 80.0, f'{ds_name} accuracy {r["family_accuracy_pct"]}% < 80%!'
    print('[VERIFY T11 LEGACY ALL PASS] Legacy acceptable_set_match >= 80% & high-MSE prefix SHAP receipt intact (see verify_t11_shap_confirmed_alerts.py for runtime-vector confirmed-alert SHAP)', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
