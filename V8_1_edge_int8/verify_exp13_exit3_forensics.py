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
        assert r['fp_by_window_type']['pure_benign_window']['fp'] + r['fp_by_window_type']['mixed_window']['fp'] == r['total_fp']
        assert sum(r['fp_by_phase_x_window_type'].values()) == r['total_fp']
        assert sum(r['exit3_fp_by_scorer'].values()) == r['fp_by_exit'].get('exit_3', 0)
    q = d['configs']['v853_q8_0']
    fp = d['configs']['v853_fp32']
    print(
        f'[VERIFY EXP13-EXIT3-FORENSICS ALL PASS] '
        f'FP32: {fp["total_fp"]}/{fp["total_benign_packets"]} (exit3={fp["fp_by_exit"].get("exit_3",0)}, '
        f'quiet={fp["fp_by_phase"]["quiet_gap"]["fp"]}, pure_win={fp["fp_by_window_type"]["pure_benign_window"]["fp"]}) | '
        f'Q8_0: {q["total_fp"]}/{q["total_benign_packets"]} (exit3={q["fp_by_exit"].get("exit_3",0)}, '
        f'quiet={q["fp_by_phase"]["quiet_gap"]["fp"]}, pure_win={q["fp_by_window_type"]["pure_benign_window"]["fp"]})'
    )


if __name__ == '__main__':
    main()
