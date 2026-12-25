# -*- coding: utf-8 -*-
"""Verifier for `T3-Clean-6Split` LTT Ablation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent
DEFAULT_JSON = EDGE_ROOT / 'outputs' / 't3_clean_ltt_ablation' / 'T3_CLEAN_LTT_ABLATION.json'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _resolve_artifact(explicit: Path, raw_path: str, rep_path: Path) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f'Missing clean artifact: {explicit}')
        return explicit
    p_raw = Path(raw_path)
    candidates = [
        p_raw,
        REPO_ROOT / p_raw,
        rep_path.parent / p_raw.name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f'Missing clean artifact; tried: {[str(c) for c in candidates]}')


def _check_cm(m: dict, tag: str):
    tp, fp, tn, fn = m['tp'], m['fp'], m['tn'], m['fn']
    assert m['total'] == tp + fp + tn + fn, f'{tag}: total mismatch'
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    for k, v in (('f1', f1), ('recall', rec), ('fpr', fpr), ('precision', prec), ('mcc', mcc)):
        assert abs(m[k] - v) < 1e-9, f'{tag}: {k} mismatch {m[k]} vs {v}'


def _resolve_default_report(explicit: Path) -> Path:
    if explicit is not None:
        return explicit
    cands = [
        DEFAULT_JSON,
        REPO_ROOT / 'reports' / 'receipts' / 'T3_CLEAN_LTT_ABLATION.json',
    ]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f'Missing T3_CLEAN_LTT_ABLATION.json; tried {[str(c) for c in cands]}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, default=None)
    p.add_argument('--artifact', type=Path, default=None)
    args = p.parse_args()

    rep_path = _resolve_default_report(args.report).resolve()
    rep = json.loads(rep_path.read_text(encoding='utf-8'))
    cal = rep['clean_6split_calibration']
    assert cal['attack_labels_used'] is False, 'attack_labels_used must be False'

    # 1. Verify strictly zero pairwise overlap across all 6 operational splits
    ov = cal['pairwise_overlap']
    assert len(ov) == 15, f'Expected 15 pairwise checks for 6 splits, got {len(ov)}'
    assert all(v == 0 for v in ov.values()), f'Overlap detected: {ov}'
    c = cal['counts']
    assert c['total_dev_rows'] == 140000
    assert (
        c['mlp_train_rows'] + c['early_stop_val_rows'] + c['conformal_cal_slice_total_rows']
        + c['ltt_exit1_cal_rows'] + c['ltt_exit2_cal_rows'] + c['dev_audit_holdout_rows']
    ) == 140000, '6-split sum != 140000'
    assert abs(cal['delta_per_exit_union_bound'] - cal['delta_total'] / 2.0) < 1e-12

    # 2. Verify exp_1_3 exact 0-diff harness parity
    par = rep['exp_1_3_harness_parity']
    assert par['exact_match'] is True, f'Harness parity failed: {par}'
    assert par['delta_tp'] == 0 and par['delta_fp'] == 0 and par['delta_tn'] == 0 and par['delta_fn'] == 0

    # 3. Verify all comparison rows recompute exactly from integer CM
    expected_ds = {'exp_1_3', 'exp_1_2b', 't4_blind_8h', '4ds_mqtt_ids2020_260k', '4ds_gothx_v1', '4ds_mqttset', '4ds_edge'}
    got_ds = {x['dataset'] for x in rep['comparisons']}
    assert got_ds == expected_ds, f'Dataset mismatch: {got_ds} vs {expected_ds}'

    for comp in rep['comparisons']:
        dn = comp['dataset']
        for var in ('orig_t3', 'clean_6split'):
            _check_cm(comp[var]['metrics'], f'{dn}/{var}')
        mo = comp['orig_t3']['metrics']
        mc = comp['clean_6split']['metrics']
        assert comp['delta_fp'] == mc['fp'] - mo['fp']
        assert comp['delta_fn'] == mc['fn'] - mo['fn']

    # 4. Verify pooled 4DS counts & compute engine_exits pooled EE%
    for var in ('orig_t3', 'clean_6split'):
        pd = rep['pooled_4ds'][var]
        assert pd['total_processed_packets'] == 1243801
        assert pd['labeled_packets'] == 1239325
        assert pd['unknown_packets'] == 4476
        _check_cm(pd['metrics'], f'pooled_4ds/{var}')

    eng_ee = {}
    for var in ('orig_t3', 'clean_6split'):
        e1 = sum(c[var]['engine_exits']['exit1'] for c in rep['comparisons'] if c['dataset'].startswith('4ds_'))
        e2 = sum(c[var]['engine_exits']['exit2'] for c in rep['comparisons'] if c['dataset'].startswith('4ds_'))
        e3 = sum(c[var]['engine_exits']['exit3'] for c in rep['comparisons'] if c['dataset'].startswith('4ds_'))
        assert (e1 + e2 + e3) == 1243801, f'pooled_4ds/{var} engine_exits sum != 1243801'
        eng_ee[var] = (e1 + e2) / float(e1 + e2 + e3) * 100.0

    # 5. Verify clean artifact exists & exact SHA-256 matches
    art_path = _resolve_artifact(args.artifact, cal['artifact_path'], rep_path)
    got_sha = _sha256(art_path)
    assert got_sha == cal['artifact_sha256'], f'Artifact SHA mismatch: {got_sha} != {cal["artifact_sha256"]}'
    e1 = cal['holdout_ltt_audit']['0.01']['exit1']
    e2 = cal['holdout_ltt_audit']['0.01']['exit2']
    cas = cal['holdout_ltt_audit']['0.01']['cascade_total']
    print(
        f'[VERIFY T3-CLEAN ALL PASS] 6-split pairwise overlap=0 (15/15) | '
        f'exp_1_3 harness parity diff=0 | artifact SHA=OK ({art_path.name}) | '
        f'pooled_4ds=1,243,801 (1,239,325 labeled; EE_engine={eng_ee["orig_t3"]:.2f}%->{eng_ee["clean_6split"]:.2f}%) | '
        f'holdout eps=0.01: E1 R_joint={e1["r_joint"]*100:.3f}% (EE {e1["ee_rate"]*100:.2f}%), '
        f'E2 R_joint={e2["r_joint"]*100:.3f}% (EE {e2["ee_rate"]*100:.2f}%), '
        f'Cascade R_joint={cas["r_joint"]*100:.3f}% (R_cond={cas["r_conditional"]*100:.3f}%, EE {cas["ee_rate"]*100:.2f}%)',
        flush=True,
    )


if __name__ == '__main__':
    main()
