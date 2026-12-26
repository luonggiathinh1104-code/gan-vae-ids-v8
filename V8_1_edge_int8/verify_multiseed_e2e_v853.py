# -*- coding: utf-8 -*-
"""Deterministic verifier for MULTISEED_E2E_V853.json (supports bare GitHub clone fallback)."""
import argparse
import json
import math
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _resolve_json(arg_path: Path = None) -> Path:
    if arg_path is not None:
        return arg_path
    local = EDGE_ROOT / 'outputs' / 'multiseed_e2e_v853' / 'MULTISEED_E2E_V853.json'
    if local.is_file():
        return local
    fallback = REPO_ROOT / 'reports' / 'receipts' / 'MULTISEED_E2E_V853.json'
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f'Missing MULTISEED_E2E_V853.json at {local} or {fallback}')


def _check_counts(m: dict, expected_n: int, label: str):
    tp, fp, tn, fn = m['tp'], m['fp'], m['tn'], m['fn']
    assert tp + fp + tn + fn == expected_n, f'{label}: total mismatch {tp+fp+tn+fn} != {expected_n}'
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    assert abs(f1 - m['f1']) < 1e-6, f'{label}: F1 mismatch'
    assert abs(fpr - m['fpr']) < 1e-6, f'{label}: FPR mismatch'
    assert abs(mcc - m['mcc']) < 1e-6, f'{label}: MCC mismatch'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json', type=Path, default=None)
    args = p.parse_args()

    d = json.loads(_resolve_json(args.json).read_text(encoding='utf-8'))
    assert len(d['per_seed']) >= 3
    assert d['epochs_max'] == 100
    assert d['refit_source'] == 'train_benign_edge_only'
    assert d['benign_refit_packets'] == 50000, f'Unexpected benign_refit_packets: {d["benign_refit_packets"]}'
    assert d['refit_vs_dev_packet_overlap'] == 0
    assert set(d['refit_pcaps']).isdisjoint(set(d['dev_pcaps']))
    oa = d['overlap_audit']
    assert oa['exact_ts_and_bytes_overlap'] == 0, f'Exact overlap != 0: {oa}'
    assert oa['refit_packets'] == 50000 and oa['dev_packets'] == 140000, f'Overlap audit counts mismatch: {oa}'
    assert oa['min_time_delta_seconds_among_same_bytes'] is not None and oa['min_time_delta_seconds_among_same_bytes'] > 600.0, f'Suspicious min_dt: {oa}'
    for r in d['per_seed']:
        assert r['refit_groups']['diversity'] >= 1 and r['refit_groups']['quality_exit'] >= 1
        _check_counts(r['t4_blind_8h'], 1237447, f'seed{r["seed"]}:t4')
        _check_counts(r['exp_1_3'], 194883, f'seed{r["seed"]}:exp13')
    t4a = d['aggregate']['t4_blind_8h']
    e13a = d['aggregate']['exp_1_3']
    print(
        f'[VERIFY MULTISEED-E2E ALL PASS] n={len(d["per_seed"])} seeds | zero_overlap=0 | '
        f'refit={d["benign_refit_packets"]:,} | '
        f't4 F1={t4a["f1"]["mean"]*100:.3f}%±{t4a["f1"]["sd"]*100:.3f}% FPR={t4a["fpr"]["mean"]*100:.3f}%±{t4a["fpr"]["sd"]*100:.3f}% | '
        f'exp13 F1={e13a["f1"]["mean"]*100:.3f}%±{e13a["f1"]["sd"]*100:.3f}% FPR={e13a["fpr"]["mean"]*100:.3f}%±{e13a["fpr"]["sd"]*100:.3f}%'
    )


if __name__ == '__main__':
    main()
