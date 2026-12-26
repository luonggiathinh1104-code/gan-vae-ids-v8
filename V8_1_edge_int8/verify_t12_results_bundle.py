# -*- coding: utf-8 -*-
"""Deterministic verification script for T12 `results/` bundle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent

EXPECTED_TABLES = [
    'Table1_datasets.csv',
    'Table2_main_results.csv',
    'Table3_baselines_rpi4.csv',
    'Table4_ablation_5x_rpi4.csv',
    'Table5_per_attack_latency.csv',
    'Table6_t7_speedopt.csv',
    'Table7_t8_at_sensitivity_poisoning.csv',
    'Table8_t9_window_pareto.csv',
    'Table9_t10_quant_sensitivity.csv',
    'Table10_t11_xai_4ds_shap.csv',
    'Table11_t4_blind8h_unified_mcc.csv',
    'Table12_mcnemar_and_t3_audit.csv',
    'Table13_peak_flood_and_rolling_q99.csv',
    'Table14_exp1_1_lan_benign_and_exp1_2_interleaved.csv',
    'Table15_scientific_controls_and_small_tests.csv',
    'Table16_review_round2_diagnostics.csv',
]

EXPECTED_FIGS = [
    'Figure1_architecture_3exit_conformal',
    'Figure2_conformal_ltt_curves',
    'Figure3_rpi4_throughput_stress',
    'Figure4_profile_breakdown',
    'Figure5_at_coldstart_poisoning',
    'Figure6_window_pareto_f1_latency',
    'Figure7_t4_blind_8h_fpr_stability',
    'Figure8_t10_quant_sensitivity',
    'Figure9_roc_inversion_score_dist',
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=EDGE_ROOT / 'results')
    args = p.parse_args()

    out_dir = args.dir.resolve()
    manifest_p = out_dir / 'RESULTS_MANIFEST.json'
    assert manifest_p.is_file(), f'Missing {manifest_p}'
    manifest = json.loads(manifest_p.read_text(encoding='utf-8'))

    for name in EXPECTED_TABLES:
        fp = out_dir / 'tables' / name
        assert fp.is_file() and fp.stat().st_size > 50, f'Missing/empty table {fp}'
        with fp.open('r', encoding='utf-8-sig', newline='') as f:
            rows = list(csv.reader(f))
        assert len(rows) >= 2, f'Table {name} has no data rows'
        rel = fp.relative_to(out_dir).as_posix()
        assert manifest['files'][rel]['sha256'] == _sha256(fp), f'SHA mismatch: {rel}'

    # Verify Table 1 has no stale "zero-shot" claim and includes the pre-locked blind sets
    t1_txt = (out_dir / 'tables' / 'Table1_datasets.csv').read_text(encoding='utf-8-sig')
    assert 'zero-shot' not in t1_txt.lower(), 'Table1_datasets.csv must not claim zero-shot for gothx_v1!'
    for ds_req in ('t3_blind', 't4_blind_8h', 'exp_1_1b_lan_benign_blind', 'exp_1_2b_interleaved_blind'):
        assert ds_req in t1_txt, f'Table1_datasets.csv missing dataset row: {ds_req}'

    # Verify Table 3 J_per_pkt is explicitly NOT_MEASURED (never fabricated) and PR_AUC/ROC_AUC have no N/A
    with (out_dir / 'tables' / 'Table3_baselines_rpi4.csv').open('r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            assert r['J_per_pkt'] == 'NOT_MEASURED', f'Unexpected J_per_pkt value: {r["J_per_pkt"]}'
            assert r['PR_AUC'] not in ('N/A', ''), f'Missing PR_AUC in Table3 for {r["Model"]}'
            assert r['ROC_AUC'] not in ('N/A', ''), f'Missing ROC_AUC in Table3 for {r["Model"]}'

    # Regression guard: 4 adaptive rolling baselines must NOT reuse base model throughput in Table11
    n_adapt_t11 = 0
    with (out_dir / 'tables' / 'Table11_t4_blind8h_unified_mcc.csv').open('r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['Group'] == 't4_blind_8h_unsupervised_benign_only_adaptive':
                n_adapt_t11 += 1
                assert r['Throughput_pps'] == 'NOT_MEASURED', (
                    f'Adaptive baseline {r["Model_or_Config"]} reused throughput {r["Throughput_pps"]} instead of NOT_MEASURED'
                )
    assert n_adapt_t11 == 4, f'Expected 4 adaptive baseline rows in Table11, got {n_adapt_t11}'

    for base in EXPECTED_FIGS:
        for ext in ('.png', '.pdf'):
            fp = out_dir / 'figures' / f'{base}{ext}'
            assert fp.is_file() and fp.stat().st_size > 2048, f'Missing/empty figure {fp}'
            rel = fp.relative_to(out_dir).as_posix()
            assert manifest['files'][rel]['sha256'] == _sha256(fp), f'SHA mismatch: {rel}'

    pm = out_dir / 'ALGORITHM_PSEUDOCODE.md'
    assert pm.is_file() and pm.stat().st_size > 500
    assert manifest['files']['ALGORITHM_PSEUDOCODE.md']['sha256'] == _sha256(pm)

    print(
        f'[VERIFY T12 ALL PASS] dir={out_dir} | tables={len(EXPECTED_TABLES)} | '
        f'figures={len(EXPECTED_FIGS)}x2 | manifest_files={manifest["file_count"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
