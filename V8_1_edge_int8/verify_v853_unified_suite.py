# -*- coding: utf-8 -*-
"""Deterministic verifier for V853_UNIFIED_SUITE.json (supports bare GitHub clone fallback)."""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _resolve_json(arg_path: Path = None) -> Path:
    if arg_path is not None:
        return arg_path
    local = EDGE_ROOT / 'outputs' / 'v853_unified_suite' / 'V853_UNIFIED_SUITE.json'
    if local.is_file():
        return local
    fallback = REPO_ROOT / 'reports' / 'receipts' / 'V853_UNIFIED_SUITE.json'
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f'Missing V853_UNIFIED_SUITE.json at {local} or {fallback}')


def _check_metrics(row: dict, label: str):
    tp, fp, tn, fn = int(row['tp']), int(row['fp']), int(row['tn']), int(row['fn'])
    assert tp + fp + tn + fn == int(row['scored_packets']), f'{label}: sum mismatch'
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    assert abs(f1 - row['f1']) < 1e-6, f'{label}: F1 mismatch'
    assert abs(fpr - row['fpr']) < 1e-6, f'{label}: FPR mismatch'
    assert abs(rec - row['recall']) < 1e-6, f'{label}: Recall mismatch'
    assert abs(mcc - row['mcc']) < 1e-6, f'{label}: MCC mismatch'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json', type=Path, default=None)
    args = p.parse_args()

    jp = _resolve_json(args.json)
    d = json.loads(jp.read_text(encoding='utf-8'))

    assert d['canonical_entry_point'] == 'V8_1_edge_int8/run_v8_edge.py'
    assert set(d['four_ds'].keys()) == {'v853_fp32', 'v853_q8_0', 'v852_t3_fp32_canonical', 'v852_t3_q8_0_canonical'}
    for cfg, info in d['four_ds'].items():
        for ds, r in info['per_dataset'].items():
            _check_metrics(r, f'4ds:{cfg}:{ds}')
            for ex_k in ('exit_1', 'exit_2', 'exit_3'):
                _check_metrics(r['per_exit_scorer'][ex_k], f'4ds:{cfg}:{ds}:{ex_k}')
        _check_metrics(info['pooled'], f'4ds:{cfg}:POOLED')
        assert info['pooled']['total_packets'] == 1243801, f'{cfg}: 4ds total != 1243801'

    # Check IDS2020 canonical parity against Table2_main_results (FP=11,859, FPR=8.337%)
    ids_q8 = d['four_ds']['v852_t3_q8_0_canonical']['per_dataset']['mqtt_ids2020_260k']
    assert ids_q8['fp'] == 11859 and ids_q8['tp'] == 113278, f'IDS2020 canonical mismatch: {ids_q8}'

    # Check t4_blind_8h
    assert d['t4_blind_8h']['total_packets'] == 1237447
    for cfg, r in d['t4_blind_8h']['configs'].items():
        _check_metrics(r, f't4:{cfg}')
        assert r['total_packets'] == 1237447
        for ex_k in ('exit_1', 'exit_2', 'exit_3'):
            _check_metrics(r['per_exit_scorer'][ex_k], f't4:{cfg}:{ex_k}')

    # Check LAN blind suites
    for sk, exp_n in [('exp_1_1b', 13012), ('exp_1_2b', 178835), ('exp_1_3', 194883)]:
        info = d['lan_blind_suites'][sk]
        assert info['total_packets'] == exp_n
        assert info['blind_status_for_v853'] == 'pre_locked_blind_for_v853'
        for cfg, r in info['configs'].items():
            _check_metrics(r, f'{sk}:{cfg}')
            assert r['total_packets'] == exp_n
            if sk == 'exp_1_3':
                q0, b0 = r['quiet_benign'], r['burst_benign']
                assert q0['time_tolerance_seconds'] == 0.0 and b0['time_tolerance_seconds'] == 0.0
                assert q0['total'] + b0['total'] == 22655, f'{sk}:{cfg}: tol=0s benign sum != 22655'
                assert b0['total'] == 3313 and b0['fp'] == 844 and q0['fp'] == 1663, f'{sk}:{cfg}: tol=0s mismatch {q0} {b0}'
                q1, b1 = r['quiet_benign_tol_1_5s'], r['burst_benign_tol_1_5s']
                assert q1['time_tolerance_seconds'] == 1.5 and b1['time_tolerance_seconds'] == 1.5
                assert q1['total'] + b1['total'] == 22655, f'{sk}:{cfg}: tol=1.5s benign sum != 22655'
                assert b1['total'] == 3924 and b1['fp'] == 870 and q1['fp'] == 1637, f'{sk}:{cfg}: tol=1.5s mismatch {q1} {b1}'

    # Honest t3_blind status check
    assert d['t3_blind_reference']['per_exit_fpr_status'] == 'NOT_MEASURED_ON_PC_RAW_PCAPS_ON_RPI4'

    v853_p = d['four_ds']['v853_fp32']['pooled']
    v853_t4 = d['t4_blind_8h']['configs']['v853_fp32']
    v853_e13 = d['lan_blind_suites']['exp_1_3']['configs']['v853_fp32']
    print(
        f'[VERIFY V853-UNIFIED ALL PASS] '
        f'4DS_FP32 F1={v853_p["f1"]*100:.3f}% FPR={v853_p["fpr"]*100:.3f}% | '
        f't4_FP32 F1={v853_t4["f1"]*100:.3f}% FPR={v853_t4["fpr"]*100:.3f}% | '
        f'exp13_FP32 F1={v853_e13["f1"]*100:.3f}% FPR={v853_e13["fpr"]*100:.3f}% | '
        f'IDS2020_canonical FP={ids_q8["fp"]}'
    )


if __name__ == '__main__':
    main()
