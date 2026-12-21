# -*- coding: utf-8 -*-
"""Unified end-to-end runner for GAN-VAE IDS V8.5.2+T3 (train -> export -> eval -> XAI -> T2)."""
import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

ROOT = Path(__file__).resolve().parent
EDGE = ROOT / 'V8_1_edge_int8'
EXP = ROOT / 'V8_1Exp'
T2 = ROOT / 'T2_mqtt_testbed'


def _run(cmd):
    print('[RUN]', ' '.join(str(x) for x in cmd), flush=True)
    subprocess.check_call([str(x) for x in cmd], cwd=str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--stage',
        default='quick',
        choices=['quick', 'train-base', 'train-t3', 'export-q8', 'train-t4', 'eval-4ds', 'eval-t4-blind', 'eval-t8', 'eval-t9', 'xai', 't2-verify', 'all'],
    )
    args = p.parse_args()
    py = sys.executable

    if args.stage == 'quick':
        shutil.rmtree(ROOT / '_smoke', ignore_errors=True)
        _run([py, ROOT / 'training' / 'train_base_ganvae.py', '--epochs', '2', '--max-per-file', '1000', '--out', ROOT / '_smoke' / 'base_ganvae'])
        _run([py, EDGE / 'verify_t7_optimization.py'])
        _run([py, EDGE / 'verify_resume_edge.py', 'int8_ptq_mixed'])
        _run([
            py, EDGE / 'run_v8_edge.py',
            '--precision', 'int8_ptq_mixed', '--ort-threads', '1',
            '--conformal-eefp', '--adaptive-behavior',
            '--limit-per-file', '1000',
            '--pcap', ROOT / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap',
            '--out', ROOT / '_smoke' / 'edge_infer_1k',
        ])
        _run([py, EXP / 'test_v8_1exp.py'])
        _run([py, T2 / 'verify_t2_toolkit.py'])
        _run([py, EDGE / 'verify_t12_results_bundle.py', '--dir', ROOT / 'results'])
        print('[PIPELINE QUICK ALL PASS]', flush=True)
        return

    if args.stage in ('train-base', 'all'):
        _run([py, ROOT / 'training' / 'train_base_ganvae.py', '--out', ROOT / 'outputs' / 'base_ganvae_trained'])
    if args.stage in ('export-q8', 'all'):
        _run([py, EDGE / 'export_and_quantize.py'])
    if args.stage in ('train-t3', 'all'):
        _run([py, EDGE / 'train_conformal_eefp.py', '--out-dir', ROOT / 'outputs' / 't3_conformal_trained'])
    if args.stage in ('train-t4', 'all'):
        _run([py, EDGE / 't4_train_baselines.py', '--out', ROOT / 'outputs' / 't4_baselines_trained'])
    if args.stage in ('eval-4ds', 'all'):
        _run([py, EDGE / 'benchmark_all_4_datasets.py', '--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--conformal-eefp', '--out', ROOT / 'outputs' / 'eval_4ds_t3'])
    if args.stage in ('eval-t4-blind',):
        archive = ROOT / 'datasets' / 't4_blind_8h' / 't4_blind_8h_locked_dataset.tar.gz'
        extract_dir = ROOT / 'outputs' / 't4_blind_8h_data'
        if not (extract_dir / 'locked' / 'LOCK.json').is_file():
            extract_dir.mkdir(parents=True, exist_ok=True)
            print(f'[EXTRACT] {archive} -> {extract_dir}', flush=True)
            with tarfile.open(archive, 'r:gz') as tf:
                tf.extractall(extract_dir)
        _run([
            py, T2 / 'evaluate_t2_locked.py',
            '--lock-dir', extract_dir / 'locked',
            '--edge-root', EDGE,
            '--precisions', 'int8_ptq_mixed', 'fp32',
            '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
            '--out-dir', ROOT / 'outputs' / 'eval_t4_blind_8h',
        ])
    workers = str(min(4, max(1, os.cpu_count() or 2)))
    if args.stage in ('eval-t8', 'all'):
        _run([py, EDGE / 't8_at_analysis.py', '--workers', workers, '--out', ROOT / 'outputs' / 't8_at_analysis'])
    if args.stage in ('eval-t9', 'all'):
        _run([py, EDGE / 't9_window_pareto.py', '--workers', workers, '--out', ROOT / 'outputs' / 't9_window_pareto'])
    if args.stage in ('xai', 'all'):
        _run([py, EXP / 'test_v8_1exp.py'])
    if args.stage in ('t2-verify', 'all'):
        _run([py, T2 / 'verify_t2_toolkit.py'])


if __name__ == '__main__':
    main()
