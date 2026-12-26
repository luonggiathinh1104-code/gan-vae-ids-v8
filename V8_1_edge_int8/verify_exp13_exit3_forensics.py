# -*- coding: utf-8 -*-
"""Deterministic verifier for EXP13_EXIT3_FORENSICS.json (supports bare GitHub clone fallback)."""
import argparse
import json
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _resolve_json(arg_path: Path = None) -> Path:
    if arg_path is not None:
        return arg_path
    local = EDGE_ROOT / 'outputs' / 'exp13_exit3_forensics' / 'EXP13_EXIT3_FORENSICS.json'
    if local.is_file():
        return local
    fallback = REPO_ROOT / 'reports' / 'receipts' / 'EXP13_EXIT3_FORENSICS.json'
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f'Missing EXP13_EXIT3_FORENSICS.json at {local} or {fallback}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json', type=Path, default=None)
    args = p.parse_args()

    d = json.loads(_resolve_json(args.json).read_text(encoding='utf-8'))
    assert d['total_packets'] == 194883
    for k in ('v853_fp32', 'v853_q8_0'):
        r = d['configs'][k]
        assert r['total_benign_packets'] == 22655
        assert sum(r['fp_by_exit'].values()) == r['total_fp']
        assert r['fp_by_phase']['quiet_gap']['fp'] + r['fp_by_phase']['during_attack_burst']['fp'] == r['total_fp']
        assert r['fp_by_phase']['quiet_gap']['fp'] == 1663 and r['fp_by_phase']['during_attack_burst']['fp'] == 844
        assert r['fp_by_phase_tol_1_5s']['quiet_gap']['fp'] + r['fp_by_phase_tol_1_5s']['during_attack_burst']['fp'] == r['total_fp']
        assert r['fp_by_phase_tol_1_5s']['quiet_gap']['fp'] == 1637 and r['fp_by_phase_tol_1_5s']['during_attack_burst']['fp'] == 870
        assert r['fp_by_window_type']['pure_benign_window']['fp'] + r['fp_by_window_type']['mixed_window']['fp'] == r['total_fp']
        assert sum(r['fp_by_phase_x_window_type'].values()) == r['total_fp']
        assert sum(r['fp_by_adaptation_state_x_window_type'].values()) == r['total_fp']
        assert sum(r['exit3_fp_by_scorer'].values()) == r['fp_by_exit'].get('exit_3', 0)
        at = r['at_state_summary']
        assert at['first_at_update_window'] == 4, f'{k}: first_at_update_window != 4'
        assert at['warmup_windows_list'] == [2, 3], f'{k}: warmup_windows_list != [2, 3]'
        assert at['refreshed_windows'] == [4, 5, 7, 237, 407, 408], f'{k}: refreshed_windows mismatch'
        pa = r['pure_benign_by_adaptation_state']
        assert pa['source_nominal']['fp'] == 113 and pa['source_nominal']['total_benign'] == 113
        assert pa['warming_up']['fp'] == 501 and pa['warming_up']['total_benign'] == 630
        assert pa['adapted']['fp'] == 937 and pa['adapted']['total_benign'] == 14786
        assert sum(v['fp'] for v in pa.values()) == 1551
        assert sum(v['total_benign'] for v in pa.values()) == 15529
        assert sum(r['all_fp_by_scorer_reference_generation'].values()) == r['total_fp'] == 2507
    q = d['configs']['v853_q8_0']
    fp = d['configs']['v853_fp32']
    pa_fp = fp['pure_benign_by_adaptation_state']
    print(
        f'[VERIFY EXP13-EXIT3-FORENSICS ALL PASS] '
        f'FP32: {fp["total_fp"]}/{fp["total_benign_packets"]} (exit3={fp["fp_by_exit"].get("exit_3",0)}, '
        f'tol0s={fp["fp_by_phase"]["quiet_gap"]["fp"]}/{fp["fp_by_phase"]["during_attack_burst"]["fp"]}, '
        f'pure_win={pa_fp["source_nominal"]["fp"]}/{pa_fp["warming_up"]["fp"]}/{pa_fp["adapted"]["fp"]}) | '
        f'Q8_0: {q["total_fp"]}/{q["total_benign_packets"]} (exit3={q["fp_by_exit"].get("exit_3",0)}, '
        f'refreshed={q["at_state_summary"]["refreshed_windows"]})'
    )


if __name__ == '__main__':
    main()
