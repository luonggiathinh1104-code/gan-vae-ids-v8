# -*- coding: utf-8 -*-
"""Deterministic verification script for T9 Window-Latency-F1 Pareto (`t9_window_pareto.py`)."""
import argparse
import json
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent


def _check_cm(rec: dict, label: str):
    tp, fp, fn, tn = int(rec['tp']), int(rec['fp']), int(rec['fn']), int(rec['tn'])
    assert min(tp, fp, fn, tn) >= 0, f'Negative CM in {label}'
    assert tp + fp + fn + tn + int(rec['unknown']) == int(rec['packets']), f'Sum mismatch in {label}'
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_v = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    assert abs(prec - rec['precision']) < 1e-9, f'Prec mismatch in {label}'
    assert abs(rec_v - rec['recall']) < 1e-9, f'Rec mismatch in {label}'
    assert abs(f1 - rec['f1']) < 1e-9, f'F1 mismatch in {label}'
    assert abs(fpr - rec['fpr']) < 1e-9, f'FPR mismatch in {label}'


def _check_lat(rec: dict, label: str):
    assert 0.0 <= rec['p50_ms'] <= rec['p95_ms'] <= rec['p99_ms'] <= rec['max_ms'] + 1e-6, (
        f'Non-monotonic latency in {label}: {rec["p50_ms"]}, {rec["p95_ms"]}, {rec["p99_ms"]}, {rec["max_ms"]}'
    )


def _check_pareto(records: list, pareto_keys: list, label: str):
    pk = set(pareto_keys)
    assert len(pk) >= 1, f'Empty Pareto set in {label}'
    for a in records:
        dom = any(
            (b['p95_ms'] <= a['p95_ms'] and b['f1'] >= a['f1']) and (b['p95_ms'] < a['p95_ms'] or b['f1'] > a['f1'])
            for b in records if b is not a
        )
        assert (a['config_key'] in pk) == (not dom), f'Pareto mismatch for {label}/{a["config_key"]}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=EDGE_ROOT / 'outputs' / 't9_window_pareto')
    args = p.parse_args()

    out_dir = args.dir.resolve()
    jpath = out_dir / 'T9_WINDOW_PARETO.json'
    assert jpath.is_file(), f'Missing {jpath}'
    doc = json.loads(jpath.read_text(encoding='utf-8'))

    assert len(doc['gothx_grid_32']) == 32, f'Expected 32 gothx configs, got {len(doc["gothx_grid_32"])}'
    assert len(doc['tier_4ds_rows']) == 32, f'Expected 32 (8x4) tier rows, got {len(doc["tier_4ds_rows"])}'
    assert len(doc['pooled_4ds_8']) == 8, f'Expected 8 pooled configs, got {len(doc["pooled_4ds_8"])}'
    assert len(doc['gothx_seq_throughput_8']) == 8

    for r in doc['gothx_grid_32']:
        _check_cm(r, f'gothx32/{r["config_key"]}')
        _check_lat(r, f'gothx32/{r["config_key"]}')
    for r in doc['tier_4ds_rows']:
        _check_cm(r, f'tier/{r["dataset"]}/{r["config_key"]}')
        _check_lat(r, f'tier/{r["dataset"]}/{r["config_key"]}')
    for r in doc['pooled_4ds_8']:
        _check_cm(r, f'pooled/{r["config_key"]}')
        _check_lat(r, f'pooled/{r["config_key"]}')

    _check_pareto(doc['gothx_grid_32'], doc['pareto_gothx32_keys'], 'gothx32')
    _check_pareto(doc['pooled_4ds_8'], doc['pareto_4ds_keys'], 'pooled_4ds')

    for fn in ('T9_WINDOW_PARETO.md', 'T9_FIG6_PARETO_LATENCY_F1.png', 'T9_FIG6_PARETO_LATENCY_F1.pdf'):
        fp = out_dir / fn
        assert fp.is_file() and fp.stat().st_size > 1024, f'Missing/empty {fp}'

    print(
        f'[VERIFY T9 ALL PASS] dir={out_dir} | gothx32=32 | 4ds_tier=8x4 | '
        f'pareto_4ds={len(doc["pareto_4ds_keys"])} | rpi4_pts={len(doc["rpi4_t3_blind_points"])}',
        flush=True,
    )


if __name__ == '__main__':
    main()
