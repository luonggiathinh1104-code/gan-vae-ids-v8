# -*- coding: utf-8 -*-
"""Deterministic verifier for CLEAN_EE_SERFLING_BENCH.json (supports bare GitHub clone fallback)."""
import argparse
import json
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _resolve_json(arg_path: Path = None) -> Path:
    if arg_path is not None:
        return arg_path
    local = EDGE_ROOT / 'outputs' / 'clean_ee_and_serfling_bench' / 'CLEAN_EE_SERFLING_BENCH.json'
    if local.is_file():
        return local
    fallback = REPO_ROOT / 'reports' / 'receipts' / 'CLEAN_EE_SERFLING_BENCH.json'
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f'Missing CLEAN_EE_SERFLING_BENCH.json at {local} or {fallback}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json', type=Path, default=None)
    args = p.parse_args()

    d = json.loads(_resolve_json(args.json).read_text(encoding='utf-8'))
    assert d['sequential_single_process'] is True and d['ort_threads'] == 1
    assert d['repeats'] >= 3
    for vk in ('v853_fp32', 'v853_q8_0'):
        af = d['part_a_full_t4'][vk]
        assert af['with_ee']['packets_emitted'] == 1237447
        assert af['no_ee']['packets_emitted'] == 1237447
        assert af['with_ee']['decoder_forward_rows_total'] < af['no_ee']['decoder_forward_rows_total']
        asub = d['part_a_subset_3x'][vk]
        assert len(asub['with_ee']['neural_only_seconds']['runs']) == d['repeats']
        assert len(asub['no_ee']['neural_only_seconds']['runs']) == d['repeats']
    for vk in ('v852_t3_q8_0', 'v853_fp32'):
        bf = d['part_b_full_t4'][vk]
        ms, mf = bf['serfling']['metrics'], bf['fixed_128']['metrics']
        assert ms['tp'] + ms['fp'] + ms['tn'] + ms['fn'] == 1237447
        assert mf['tp'] + mf['fp'] + mf['tn'] + mf['fn'] == 1237447
        bs = d['part_b_subset_3x'][vk]
        assert len(bs['serfling']['wall_seconds']['runs']) == d['repeats']
        assert len(bs['fixed_128']['wall_seconds']['runs']) == d['repeats']

    fp_a = d['part_a_full_t4']['v853_fp32']['savings_with_ee_vs_no_ee']
    q_b = d['part_b_full_t4']['v852_t3_q8_0']
    fp_b = d['part_b_full_t4']['v853_fp32']
    print(
        f'[VERIFY CLEAN-EE-SERFLING ALL PASS] '
        f'FullEE_FP32 neural_saved={fp_a["neural_only_saved_pct"]:.2f}% dec_saved={fp_a["decoder_rows_saved_pct"]:.2f}% pipe_saved={fp_a["pipeline_saved_pct"]:.2f}% | '
        f'Serfling_V852_Q8={q_b["delta_pct_median"]:+.2f}% | Serfling_V853_FP32={fp_b["delta_pct_median"]:+.2f}%'
    )


if __name__ == '__main__':
    main()
