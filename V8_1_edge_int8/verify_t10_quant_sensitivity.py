# -*- coding: utf-8 -*-
"""Deterministic verification contract for T10 quantization sensitivity analysis."""
import json
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent


def main() -> int:
    out_dir = EDGE_ROOT / 'outputs' / 't10_quant_sensitivity'
    j = out_dir / 'T10_QUANT_SENSITIVITY.json'
    m = out_dir / 'T10_QUANT_SENSITIVITY.md'
    p = out_dir / 'T10_QUANT_SENSITIVITY.png'
    pdf = out_dir / 'T10_QUANT_SENSITIVITY.pdf'
    for fp in (j, m, p, pdf):
        assert fp.is_file() and fp.stat().st_size > 100, f'Missing/empty {fp}'
    doc = json.loads(j.read_text(encoding='utf-8'))
    assert doc['repeats'] >= 5
    assert 'W8A32' in doc['note'] and 'W8A8' in doc['note']
    names = {v['precision'] for v in doc['variants']}
    assert {'fp32', 'int8_ptq_mixed', 'int8_dynamic'}.issubset(names), f'Missing variants: {names}'
    by_p = {v['precision']: v for v in doc['variants']}
    assert by_p['int8_ptq_mixed']['total_size_kb'] < by_p['fp32']['total_size_kb']
    assert by_p['int8_ptq_mixed']['quant_mode'] == 'W8A32'
    print(f'[VERIFY T10 ALL PASS] variants={len(doc["variants"])} | lambda_max={doc["mahalanobis_eigenvalues"]["lambda_max"]:.2f}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
