# -*- coding: utf-8 -*-
"""Deterministic verification script for T8 AT Analysis (`t8_at_analysis.py`).

Checks:
  1. Exact confusion-matrix integrity on every sensitivity, poisoning, and cold-start entry.
  2. All 5 TargetReference parameters present with expected sweep counts across 2 datasets.
  3. Recomputed Precision / Recall / F1 / FPR match stored metrics within 1e-9.
  4. Charts (`T8_SENSITIVITY_CHART.{png,pdf}`, `T8_FIG5_COLDSTART_POISONING.{png,pdf}`) exist and are non-empty.
  5. Optional parity check against `run_v8_edge.py` on a short `gothx_v1` slice.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))


def _check_cm(rec: dict, label: str):
    tp, fp, fn, tn = int(rec['tp']), int(rec['fp']), int(rec['fn']), int(rec['tn'])
    assert min(tp, fp, fn, tn) >= 0, f'Negative count in {label}'
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_v = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    assert abs(prec - rec['precision']) < 1e-9, f'Precision mismatch in {label}'
    assert abs(rec_v - rec['recall']) < 1e-9, f'Recall mismatch in {label}'
    assert abs(f1 - rec['f1']) < 1e-9, f'F1 mismatch in {label}'
    assert abs(fpr - rec['fpr']) < 1e-9, f'FPR mismatch in {label}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=EDGE_ROOT / 'outputs' / 't8_at_analysis')
    p.add_argument('--check-cli-parity', action='store_true', help='Also verify in-process runner == run_v8_edge.py on 2,000-pkt gothx_v1 slice')
    args = p.parse_args()

    out_dir = args.dir.resolve()
    json_path = out_dir / 'T8_AT_ANALYSIS.json'
    assert json_path.is_file(), f'Missing {json_path}'
    doc = json.loads(json_path.read_text(encoding='utf-8'))

    expected_params = {'quantile': 4, 'refresh_windows': 3, 'max_expansion': 3, 'min_contraction': 3, 'anchor_floor': 4}
    assert set(doc['sensitivity'].keys()) == {'gothx_v1', 'mqtt_ids2020_260k'}
    for ds, entries in doc['sensitivity'].items():
        for param, cnt in expected_params.items():
            matched = [k for k in entries if k.startswith(f'{param}=')]
            assert len(matched) == cnt, f'{ds}/{param}: expected {cnt}, got {len(matched)}'
        for k, rec in entries.items():
            _check_cm(rec, f'sensitivity/{ds}/{k}')
            assert int(rec['tp']) + int(rec['fp']) + int(rec['fn']) + int(rec['tn']) + int(rec['unknown']) == int(rec['packets'])

    for ds in ('gothx_v1', 'mqttset'):
        assert ds in doc['poisoning_gradual'], f'Missing gradual poison {ds}'
        for vn, rec in doc['poisoning_gradual'][ds].items():
            _check_cm(rec['overall'], f'poison_gradual/{ds}/{vn}/overall')
            for st, m in rec['stages'].items():
                _check_cm(m, f'poison_gradual/{ds}/{vn}/{st}')
        assert ds in doc['poisoning_warmup'], f'Missing warmup poison {ds}'
        for rk, rec in doc['poisoning_warmup'][ds].items():
            _check_cm(rec['overall'], f'poison_warmup/{ds}/{rk}/overall')
            for st, m in rec['stages'].items():
                _check_cm(m, f'poison_warmup/{ds}/{rk}/{st}')

    for ds in ('gothx_v1', 'mqttset', 'mqtt_ids2020_260k'):
        cs = doc['cold_start'][ds]
        _check_cm(cs, f'cold_start/{ds}')
        assert len(cs['windows_trace']) > 0, f'Empty cold-start trace for {ds}'

    for fn in ('T8_AT_ANALYSIS.md', 'T8_SENSITIVITY_CHART.png', 'T8_SENSITIVITY_CHART.pdf',
               'T8_FIG5_COLDSTART_POISONING.png', 'T8_FIG5_COLDSTART_POISONING.pdf'):
        fp = out_dir / fn
        assert fp.is_file() and fp.stat().st_size > 1024, f'Missing/empty output: {fp}'

    if args.check_cli_parity:
        from t8_at_analysis import run_dataset_trial, _load_dataset_spec
        lim = 2000
        inproc = run_dataset_trial('gothx_v1', 'parity_check', limit_per_file=lim, capture_windows=10)
        specs, _, _ = _load_dataset_spec('gothx_v1')
        with tempfile.TemporaryDirectory() as td:
            cli_out = Path(td) / 'cli_run'
            cmd = [
                sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
                '--precision', 'int8_ptq_mixed', '--ort-threads', '1',
                '--conformal-eefp', '--adaptive-behavior',
                '--limit-per-file', str(lim),
                '--pcap', *[str(p) for p, _ in specs],
                '--out', str(cli_out),
            ]
            rc = subprocess.call(cmd, cwd=str(DATN_ROOT), stdout=subprocess.DEVNULL)
            assert rc == 0, f'run_v8_edge.py exited {rc}'
            lbls = {i: int(lbl) for i, (_, lbl) in enumerate(specs)}
            tp = fp = fn = tn = 0
            with (cli_out / 'predictions.csv').open('r', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    y = lbls[int(r['input_file_index'])]
                    a = int(r['operational_attack'])
                    if y and a: tp += 1
                    elif y: fn += 1
                    elif a: fp += 1
                    else: tn += 1
            assert (inproc['tp'], inproc['fp'], inproc['fn'], inproc['tn']) == (tp, fp, fn, tn), (
                f"Parity mismatch! inproc={(inproc['tp'], inproc['fp'], inproc['fn'], inproc['tn'])} "
                f"vs cli={(tp, fp, fn, tn)}"
            )
            print(f'[PARITY OK] in-process == run_v8_edge.py: TP={tp} FP={fp} FN={fn} TN={tn}', flush=True)

    print(f'[VERIFY T8 ALL PASS] dir={out_dir} | datasets=3 | sensitivity=2x17 | poisoning=2x(3+4)', flush=True)


if __name__ == '__main__':
    main()
