# -*- coding: utf-8 -*-
"""Unified end-to-end runner for GAN-VAE IDS V8.5.2+T3 (train -> export -> eval -> T4/T5/T8/T9 -> verify)."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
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


def _verify_trained_windisjoint_loaded(trained_dir: Path, py: str, artifact_dir: Path = None):
    """Run a 500-pkt FP32 smoke inference and assert the runtime loads the exact freshly trained WinDisjoint artifact."""
    report_path = trained_dir / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
    rep = json.loads(report_path.read_text(encoding='utf-8'))
    art_dir = (trained_dir / 'artifact') if artifact_dir is None else Path(artifact_dir)
    pkl_path = art_dir / 'eefp_conformal_strict_pure_ai.pkl'
    smoke_dir = trained_dir / 'smoke_load_check'
    shutil.rmtree(smoke_dir, ignore_errors=True)
    _run([
        py, EDGE / 'run_v8_edge.py',
        '--precision', 'fp32', '--ort-threads', '1',
        '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream',
        '--max-packets', '512', '--max-buffer-seconds', '10.0',
        '--limit-per-file', '500',
        '--eefp-model', pkl_path,
        '--pcap', ROOT / 'datasets' / 'eval_4ds' / 'gothx_v1' / '00_mqttset_repro_normal.pcap',
        '--out', smoke_dir,
    ])
    summ = json.loads((smoke_dir / 'summary.json').read_text(encoding='utf-8'))
    cfg = json.loads((smoke_dir / 'config.json').read_text(encoding='utf-8'))
    exp_ver = 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227'
    if summ.get('eefp_artifact_version') != exp_ver:
        raise RuntimeError(f"Smoke load version mismatch: {summ.get('eefp_artifact_version')!r} != {exp_ver!r}")
    loaded_pkl = Path(summ['eefp_artifact_path']).resolve()
    if loaded_pkl != pkl_path.resolve():
        raise RuntimeError(f'Loaded EEFP pkl path mismatch: {loaded_pkl} != {pkl_path.resolve()}')
    exported = rep['exported_files']
    pkl_sha_actual = hashlib.sha256(loaded_pkl.read_bytes()).hexdigest()
    pkl_sha_expected = exported['eefp_conformal_strict_pure_ai.pkl']['sha256']
    if pkl_sha_actual != pkl_sha_expected:
        raise RuntimeError(f'Loaded EEFP pkl SHA mismatch: {pkl_sha_actual} != {pkl_sha_expected}')
    verified_onnx = cfg.get('eefp_verified_onnx_sha256', {})
    for exp_key in (
        'models/fp32/eefp_exit1_conformal.onnx',
        'models/fp32/eefp_exit2_conformal.onnx',
    ):
        if verified_onnx.get(exp_key) != exported[exp_key]['sha256']:
            raise RuntimeError(
                f'Loaded ONNX SHA mismatch for {exp_key}: {verified_onnx.get(exp_key)} != {exported[exp_key]["sha256"]}'
            )
    print(f'[TRAIN-T3 SHA CHECK PASS] Runtime loaded exact freshly trained {exp_ver} (pkl + 2 FP32 ONNX heads + MANIFEST).', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--stage',
        default='quick',
        choices=[
            'quick', 'all',
            'train-base', 'export-q8', 'train-t3', 'train-t3-legacy', 'train-t4',
            'eval-4ds', 'eval-v853-strict', 'eval-t4-blind', 'eval-t4-baselines', 'eval-t5', 'eval-t8', 'eval-t9',
            'xai', 't2-verify', 'verify-all',
        ],
    )
    p.add_argument(
        '--artifact-mode',
        choices=['release', 'trained'],
        default='release',
        help='release (default): verify released runtime/artifacts/eefp_strict_pure_ai against release receipt; trained: verify --trained-dir/artifact against --trained-dir report (no silent fallback)',
    )
    p.add_argument(
        '--trained-dir',
        type=Path,
        default=ROOT / 'outputs' / 'eefp_strict_pure_ai_clean6_trained',
        help='Output directory for train-t3 and input directory for --artifact-mode trained',
    )
    p.add_argument(
        '--install-trained-runtime',
        action='store_true',
        help='Opt-in only: overwrite runtime/artifacts/eefp_strict_pure_ai in Edge and Exp during train-t3 (default: keep trained bundle isolated under --trained-dir/artifact)',
    )
    p.add_argument(
        '--eval-limit-per-file',
        type=int,
        default=0,
        help='Optional packet limit per PCAP forwarded to eval-v853-strict (0 = full unlimited evaluation)',
    )
    p.add_argument(
        '--verify-out-dir',
        type=Path,
        default=None,
        help='Optional fresh parent directory for regression verifier receipts during verify-all (default: temp dir cleaned on exit)',
    )
    p.add_argument(
        '--include-retrain-split-test',
        action='store_true',
        help='Also run verify_release_vs_trained_split.py (isolated train-t3 + trained eval check) inside verify-all',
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
        t3_out = args.trained_dir.resolve()
        train_cmd = [py, EDGE / 'train_eefp_strict_pure_ai_clean6.py', '--out', t3_out]
        if args.install_trained_runtime:
            train_cmd.append('--install-runtime')
        _run(train_cmd)
        t3_rep = t3_out / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
        if args.install_trained_runtime:
            t3_art = EDGE / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai'
            _run([py, EDGE / 'verify_eefp_strict_pure_ai_clean6.py', '--mode', 'trained', '--json', t3_rep, '--artifact-dir', t3_art])
            _run([py, EDGE / 'verify_eefp_strict_pure_ai_clean6.py', '--mode', 'trained', '--json', t3_rep, '--artifact-dir', EXP / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai'])
        else:
            t3_art = t3_out / 'artifact'
            _run([py, EDGE / 'verify_eefp_strict_pure_ai_clean6.py', '--mode', 'trained', '--json', t3_rep, '--artifact-dir', t3_art])
        _verify_trained_windisjoint_loaded(t3_out, py, artifact_dir=t3_art)
    if args.stage == 'train-t3-legacy':
        _run([py, EDGE / 'train_conformal_eefp.py'])
        _run([py, EDGE / 'verify_conformal_eefp.py', '--out', ROOT / 'outputs' / 'verify_conformal_eefp'])
    if args.stage in ('train-t4', 'all'):
        _run([py, EDGE / 't4_train_baselines.py', '--out-dir', ROOT / 'outputs' / 't4_baselines_trained'])
    if args.stage in ('eval-4ds', 'all'):
        _run([py, EDGE / 'benchmark_all_4_datasets.py', '--precision', 'int8_ptq_mixed', '--adaptive-behavior', '--conformal-eefp', '--out', ROOT / 'outputs' / 'eval_4ds_t3'])
    workers = str(min(4, max(1, os.cpu_count() or 2)))
    if args.stage in ('eval-v853-strict', 'all'):
        _ensure_t4_blind_extracted()
        eval_cmd = [
            py, EDGE / 'eval_v853_strict_pure_ai_clean_eefp.py',
            '--in-repo-only', '--workers', workers,
        ]
        if args.eval_limit_per_file > 0:
            eval_cmd.extend(['--limit-per-file', str(args.eval_limit_per_file)])
        if args.artifact_mode == 'trained':
            t3_out = args.trained_dir.resolve()
            t3_rep = t3_out / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
            t3_art = t3_out / 'artifact'
            t3_pkl = t3_art / 'eefp_conformal_strict_pure_ai.pkl'
            t3_man = t3_art / 'MANIFEST.json'
            for req in (t3_rep, t3_pkl, t3_man):
                if not req.is_file():
                    raise FileNotFoundError(
                        f'Missing trained artifact requirement for eval-v853-strict --artifact-mode trained '
                        f'(no silent fallback to release): {req}'
                    )
            eval_out = ROOT / 'outputs' / 'eval_v853_strict_windisjoint_trained'
            eval_cmd.extend([
                '--artifact-mode', 'trained',
                '--eefp-model', t3_pkl,
                '--eefp-report', t3_rep,
                '--out', eval_out,
            ])
            _run(eval_cmd)
            _run([
                py, EDGE / 'verify_v853_strict_pure_ai_clean_eefp.py',
                '--json', eval_out / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json',
                '--expected-artifact-mode', 'trained',
                '--expected-eefp-report', t3_rep,
            ])
        else:
            eval_out = ROOT / 'outputs' / 'eval_v853_strict_windisjoint'
            eval_cmd.extend([
                '--artifact-mode', 'release',
                '--out', eval_out,
            ])
            _run(eval_cmd)
            _run([
                py, EDGE / 'verify_v853_strict_pure_ai_clean_eefp.py',
                '--json', eval_out / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json',
                '--expected-artifact-mode', 'release',
            ])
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
        _run([py, EDGE / 'verify_v853_strict_pure_ai_clean_eefp.py'])
        _run([py, EDGE / 'verify_rpi4_v853_pure_ai.py'])
        _run([py, EDGE / 'verify_pure_ai.py'])
        _run([py, EDGE / 'verify_rebuttal_lan2_docx.py'])
        if args.artifact_mode == 'trained':
            t3_out = args.trained_dir.resolve()
            t3_rep = t3_out / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
            t3_art = t3_out / 'artifact'
            if not t3_rep.is_file():
                raise FileNotFoundError(f'Missing trained EEFP report for --artifact-mode trained: {t3_rep}')
            if not t3_art.is_dir():
                raise FileNotFoundError(f'Missing trained EEFP artifact dir for --artifact-mode trained: {t3_art}')
            _run([py, EDGE / 'verify_eefp_strict_pure_ai_clean6.py', '--mode', 'trained', '--json', t3_rep, '--artifact-dir', t3_art])
            _run([py, EDGE / 'verify_pipeline_windisjoint_wiring.py', '--mode', 'trained', '--json', t3_rep, '--artifact-dir', t3_art])
        else:
            _run([py, EDGE / 'verify_eefp_strict_pure_ai_clean6.py', '--mode', 'release'])
            _run([py, EDGE / 'verify_pipeline_windisjoint_wiring.py', '--mode', 'release'])

        def _run_new_regressions(vroot: Path):
            _run([py, EDGE / 'verify_label_alignment.py', '--out', vroot / 'label_alignment'])
            _run([py, EDGE / 'verify_conformal_bundle_integrity.py', '--out', vroot / 'conformal_bundle_integrity'])
            _run([py, EDGE / 'verify_eval_artifact_mode.py', '--out', vroot / 'eval_artifact_mode'])
            if (ROOT / '.git').exists():
                _run([py, EDGE / 'verify_git_locked_bytes.py', '--repo', ROOT, '--out', vroot / 'git_locked_bytes', '--skip-wiring'])
            if args.include_retrain_split_test:
                _run([py, EDGE / 'verify_release_vs_trained_split.py', '--repo', ROOT, '--out', vroot / 'release_vs_trained_split'])

        if args.verify_out_dir is not None:
            vparent = args.verify_out_dir.resolve()
            vparent.mkdir(parents=True, exist_ok=True)
            # Preserve verifier receipts in a fresh non-overwriting directory when explicitly requested.
            keep_dir = Path(tempfile.mkdtemp(prefix='run_', dir=str(vparent)))
            _run_new_regressions(keep_dir)
        else:
            with tempfile.TemporaryDirectory(prefix='v8_verify_all_') as _td:
                _run_new_regressions(Path(_td))
        _run([py, EXP / 'test_v8_1exp.py'])
        _run([py, T2 / 'verify_t2_toolkit.py'])
        _run([py, T2 / 'verify_t2_eval.py'])
        if (EDGE / 'outputs' / 'conformal_eefp' / 'dev_unlabeled_3exit.npz').is_file():
            _run([py, EDGE / 'verify_conformal_eefp.py', '--out', ROOT / 'outputs' / 'verify_conformal_eefp'])
        print('[PIPELINE VERIFY-ALL PASS]', flush=True)


if __name__ == '__main__':
    main()
