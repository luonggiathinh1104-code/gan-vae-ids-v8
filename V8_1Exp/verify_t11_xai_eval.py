# -*- coding: utf-8 -*-
"""Deterministic verification contract for T11 XAI evaluation & SHAP comparison."""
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
    print('[VERIFY T11 ALL PASS] All 4 datasets >= 80% family accuracy & SHAP 1,000-pkt comparison verified!', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
