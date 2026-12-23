# -*- coding: utf-8 -*-
"""Unified end-to-end runner for GAN-VAE IDS V8.5.2+T3 (train -> export -> eval -> T4/T5/T8/T9 -> verify)."""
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


def _ensure_t4_blind_extracted() -> Path:
    archive = ROOT / 'datasets' / 't4_blind_8h' / 't4_blind_8h_locked_dataset.tar.gz'
    extract_dir = ROOT / 'outputs' / 't4_blind_8h_data'
    if not (extract_dir / 'locked' / 'LOCK.json').is_file():
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f'[EXTRACT] {archive} -> {extract_dir}', flush=True)
        with tarfile.open(archive, 'r:gz') as tf:
            tf.extractall(extract_dir)
    return extract_dir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--stage',
        default='quick',
        choices=[
            'quick', 'all',
            'train-base', 'export-q8', 'train-t3', 'train-t4',
            'eval-4ds', 'eval-t4-blind', 'eval-t4-baselines', 'eval-t5', 'eval-t8', 'eval-t9',
            'xai', 't2-verify', 'verify-all',
        ],
    )
    args = p.parse_args()
    py = sys.executable

    if args.stage == 'quick':
        shutil.rmtree(ROOT / '_smoke', ignore_errors=True)
        _run([py, ROOT / 'training' / 'train_base_ganvae.py', '--epochs', '2', '--max-per-file', '1000', '--out', ROOT / '_smoke' / 'base_ganvae'])
        _run([py, EDGE / 'verify_t7_optimization.py'])
        _run([py, EDGE / 'verify_resume_edge.py', 'int8_ptq_mixed'])
        _run([py, EDGE / 'verify_v853_at_opt.py', '--quick-unit'])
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
        _run([py, EDGE / 'train_conformal_eefp.py'])
        _run([py, EDGE / 'verify_conformal_eefp.py', '--out', ROOT / 'outputs' / 'verify_conformal_eefp'])
    if args.stage in ('train-t4', 'all'):
        _run([py, EDGE / 't4_train_baselines.py', '--out-dir', ROOT / 'outputs' / 't4_baselines_trained'])
    if args.stage in ('eval-4ds', 'all'):
        _run([py, EDGE / 'benchmark_all_4_datasets.py', '--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--conformal-eefp', '--out', ROOT / 'outputs' / 'eval_4ds_t3'])
    if args.stage in ('eval-t4-blind', 'all'):
        extract_dir = _ensure_t4_blind_extracted()
        _run([
            py, T2 / 'evaluate_t2_locked.py',
            '--lock-dir', extract_dir / 'locked',
            '--edge-root', EDGE,
            '--precisions', 'int8_ptq_mixed', 'fp32',
            '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
            '--out-dir', ROOT / 'outputs' / 'eval_t4_blind_8h',
        ])
    if args.stage in ('eval-t4-baselines', 'all'):
        t4_dir = ROOT / 'outputs' / 't4_baselines_trained'
        if not (t4_dir / 'T4_MODELS_MANIFEST.json').is_file():
            _run([py, EDGE / 't4_train_baselines.py', '--out-dir', t4_dir])
        extract_dir = _ensure_t4_blind_extracted()
        _run([
            py, EDGE / 't4_eval_baselines.py',
            '--mode', '4ds',
            '--models-dir', t4_dir,
            '--repeats', '3', '--ort-threads', '1',
            '--out', ROOT / 'outputs' / 'eval_t4_baselines_4ds',
        ])
        _run([
            py, EDGE / 't4_eval_baselines.py',
            '--mode', 'locked',
            '--lock-dir', extract_dir / 'locked',
            '--models-dir', t4_dir,
            '--repeats', '3', '--ort-threads', '1',
            '--out', ROOT / 'outputs' / 'eval_t4_baselines_t4_blind',
        ])
    if args.stage in ('eval-t5', 'all'):
        extract_dir = _ensure_t4_blind_extracted()
        attack_pcap = extract_dir / 'pcaps' / 'attack_session.pcap'
        if not attack_pcap.is_file():
            hits = sorted(extract_dir.rglob('attack_session.pcap'))
            if not hits:
                raise FileNotFoundError(f'attack_session.pcap not found under {extract_dir}')
            attack_pcap = hits[0]
        t5_root = ROOT / 'outputs' / 'eval_t5'
        _run([
            py, EDGE / 't5_profile_breakdown.py',
            '--pcap', attack_pcap, '--limit-per-file', '50000',
            '--out', t5_root / 'profile_breakdown',
        ])
        _run([
            py, EDGE / 't5_throughput_stress.py',
            '--pcap', attack_pcap, '--mode', 'paced',
            '--rates', '200', '500', '800', '1000', '1500', '2000',
            '--duration', '10',
            '--out', t5_root / 'throughput_stress',
        ])
        _run([
            py, EDGE / 't5_detection_latency.py',
            '--lock-dir', extract_dir / 'locked',
            '--out', t5_root / 'detection_latency',
        ])
    workers = str(min(4, max(1, os.cpu_count() or 2)))
    if args.stage in ('eval-t8', 'all'):
        _run([py, EDGE / 't8_at_analysis.py', '--workers', workers, '--out', ROOT / 'outputs' / 't8_at_analysis'])
    if args.stage in ('eval-t9', 'all'):
        _run([py, EDGE / 't9_window_pareto.py', '--workers', workers, '--out', ROOT / 'outputs' / 't9_window_pareto'])
    if args.stage == 'xai':
        _run([py, EXP / 'test_v8_1exp.py'])
    if args.stage == 't2-verify':
        _run([py, T2 / 'verify_t2_toolkit.py'])
    if args.stage in ('verify-all', 'all'):
        _run([py, EDGE / 'verify_t7_optimization.py'])
        _run([py, EDGE / 'verify_resume_edge.py', 'int8_ptq_mixed'])
        _run([py, EDGE / 'verify_v853_at_opt.py', '--quick-unit'])
        _run([py, EDGE / 'verify_adaptive_behavior.py'])
        _run([py, EDGE / 'verify_sll2_compat.py'])
        _run([py, EDGE / 'verify_t4_baselines.py', '--quick-smoke'])
        _run([py, EDGE / 'verify_t5_rpi4_suite.py'])
        _run([py, EDGE / 'verify_t12_results_bundle.py', '--dir', ROOT / 'results'])
        _run([py, EXP / 'test_v8_1exp.py'])
        _run([py, T2 / 'verify_t2_toolkit.py'])
        _run([py, T2 / 'verify_t2_eval.py'])
        if (EDGE / 'outputs' / 'conformal_eefp' / 'dev_unlabeled_3exit.npz').is_file():
            _run([py, EDGE / 'verify_conformal_eefp.py', '--out', ROOT / 'outputs' / 'verify_conformal_eefp'])
        print('[PIPELINE VERIFY-ALL PASS]', flush=True)


if __name__ == '__main__':
    main()
