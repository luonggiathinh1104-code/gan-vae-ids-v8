# -*- coding: utf-8 -*-
"""Verify checkpoint/resume exact parity for V8.1 Edge ONNX INT8."""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
_LEGACY_PCAP = DATN / 'V7_early_exit' / 'SOURCE_CHECKPOINT_GANVAE_EE_AT_20261117' / 'dataset' / 'gothx' / 'mqttset_repro_normal.pcapng'
_REPO_PCAP = DATN / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap'
SAMPLE_PCAP = _LEGACY_PCAP if _LEGACY_PCAP.is_file() else _REPO_PCAP


def main():
    precision = sys.argv[1] if len(sys.argv) > 1 else 'int8_ptq_mixed'
    out_root = EDGE_ROOT / 'outputs' / f'resume_check_{precision}'
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    full_dir = out_root / 'full'
    res_dir = out_root / 'resumed'

    # 1. Uninterrupted run (2,500 pkts)
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--pcap', str(SAMPLE_PCAP), '--limit-per-file', '2500',
        '--out', str(full_dir),
    ], cwd=str(DATN))

    # 2. Paused run at 1,350 pkts -> Resume to 2,500 pkts
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--pcap', str(SAMPLE_PCAP), '--limit-per-file', '2500',
        '--stop-after', '1350', '--out', str(res_dir),
    ], cwd=str(DATN))
    subprocess.check_call([
        sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
        '--precision', precision, '--ort-threads', '1',
        '--resume', str(res_dir),
    ], cwd=str(DATN))

    # Compare every single prediction row
    rows_a = list(csv.reader((full_dir / 'predictions.csv').open('r', encoding='utf-8')))
    rows_b = list(csv.reader((res_dir / 'predictions.csv').open('r', encoding='utf-8')))
    assert len(rows_a) == len(rows_b), f'Row count mismatch: {len(rows_a)} vs {len(rows_b)}'
    mismatches = sum(1 for a, b in zip(rows_a, rows_b) if a != b)
    hdr = rows_a[0]
    i_atk = hdr.index('operational_attack')
    # All 2,500 packets of mqttset_repro_normal.pcapng are benign (y_true = 0)
    fp = sum(1 for r in rows_a[1:] if int(r[i_atk]) == 1)
    n_rows = len(rows_a) - 1
    tn = n_rows - fp
    fpr = (fp / n_rows) if n_rows else 0.0
    res = dict(
        precision=precision,
        dataset='gothx_v1_normal_prefix_2500',
        rows=n_rows,
        fp=fp,
        tn=tn,
        fpr=round(fpr, 6),
        exact_match=(mismatches == 0),
        mismatches=mismatches,
    )
    (EDGE_ROOT / 'RESUME_CHECK_EDGE.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('[RESUME CHECK]', json.dumps(res), flush=True)
    assert mismatches == 0, f'Found {mismatches} mismatched rows!'


if __name__ == '__main__':
    main()
