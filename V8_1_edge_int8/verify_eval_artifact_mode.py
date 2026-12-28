# -*- coding: utf-8 -*-
"""Reusable regression verifier for `--artifact-mode {release,trained}` in `eval-v853-strict`.

Checks (fast, zero retraining, zero release mutation, non-zero exit on failure):
  1. Negative: `run_pipeline.py --stage eval-v853-strict --artifact-mode trained --trained-dir <missing>`
     must fail non-zero (NO silent fallback to release).
  2. Negative: `eval_v853_strict_pure_ai_clean_eefp.py --artifact-mode trained` without `--eefp-model`
     must fail non-zero.
  3. Negative: `eval_v853_strict_pure_ai_clean_eefp.py --artifact-mode release --eefp-model <any>`
     must fail non-zero.
  4. Negative: `eval_v853_strict_pure_ai_clean_eefp.py --artifact-mode trained` with mismatched report hash
     must fail non-zero.
  5. Positive: distinct valid bundle in fresh `--out/sim_trained/artifact/` passed via `--artifact-mode trained`
     must be loaded strictly by path & SHA-256 (pkl + MANIFEST + 2 FP32 ONNX heads), record `artifact_mode='trained'`
     and all hashes in `V853_STRICT_PURE_AI_CLEAN_EEFP.json`, PASS `--expected-artifact-mode trained`,
     and FAIL `--expected-artifact-mode release` (and leave release weights untouched).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _ensure_t4_present() -> bool:
    for cand in (
        EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked' / 'LOCK.json',
        REPO_ROOT / 'outputs' / 't4_blind_8h_data' / 'locked' / 'LOCK.json',
    ):
        if cand.is_file():
            return False
    arch = REPO_ROOT / 'datasets' / 't4_blind_8h' / 't4_blind_8h_locked_dataset.tar.gz'
    if not arch.is_file():
        raise FileNotFoundError(f'Missing T4 archive: {arch}')
    dst = REPO_ROOT / 'outputs' / 't4_blind_8h_data'
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arch, 'r:gz') as tf:
        tf.extractall(dst)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    eval_py = EDGE_ROOT / 'eval_v853_strict_pure_ai_clean_eefp.py'
    ver_py = EDGE_ROOT / 'verify_v853_strict_pure_ai_clean_eefp.py'
    rp_py = REPO_ROOT / 'run_pipeline.py'
    rel_dir = EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai'
    rel_pkl = rel_dir / 'eefp_conformal_strict_pure_ai.pkl'
    rel_rep_path = REPO_ROOT / 'reports' / 'receipts' / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
    rel_pkl_sha_before = _sha256(rel_pkl)

    checks = []

    def rec(name: str, ok: bool, detail: str = ''):
        checks.append({'name': name, 'passed': bool(ok), 'detail': detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f' — {detail}' if detail else ''), flush=True)

    # 1. Negative: run_pipeline.py eval-v853-strict --artifact-mode trained with missing dir
    missing_dir = out / 'does_not_exist_trained'
    p1 = subprocess.run(
        [sys.executable, '-B', str(rp_py), '--stage', 'eval-v853-strict', '--artifact-mode', 'trained', '--trained-dir', str(missing_dir)],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    msg1 = (p1.stdout + '\n' + p1.stderr).strip()
    rec('neg_pipeline_trained_missing_dir', p1.returncode != 0 and 'no silent fallback' in msg1.lower(), f'rc={p1.returncode}')

    # 2. Negative: eval script --artifact-mode trained without --eefp-model
    p2 = subprocess.run(
        [sys.executable, '-B', str(eval_py), '--in-repo-only', '--limit-per-file', '100', '--artifact-mode', 'trained', '--out', str(out / 'neg2')],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    msg2 = (p2.stdout + '\n' + p2.stderr).strip()
    rec('neg_eval_trained_missing_eefp_model', p2.returncode != 0 and 'requires explicit --eefp-model' in msg2.lower(), f'rc={p2.returncode}')

    # 3. Negative: eval script --artifact-mode release with --eefp-model
    p3 = subprocess.run(
        [sys.executable, '-B', str(eval_py), '--in-repo-only', '--limit-per-file', '100', '--artifact-mode', 'release', '--eefp-model', str(rel_pkl), '--out', str(out / 'neg3')],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    msg3 = (p3.stdout + '\n' + p3.stderr).strip()
    rec('neg_eval_release_rejects_eefp_model', p3.returncode != 0 and 'forbidden with --artifact-mode release' in msg3.lower(), f'rc={p3.returncode}')

    # 4. Prepare distinct simulated trained bundle directory & test mismatched report rejection
    sim_dir = out / 'sim_trained'
    sim_art = sim_dir / 'artifact'
    shutil.copytree(rel_dir, sim_art)
    sim_pkl = sim_art / 'eefp_conformal_strict_pure_ai.pkl'
    sim_rep_data = json.loads(rel_rep_path.read_text(encoding='utf-8'))
    sim_rep_path = sim_dir / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
    sim_rep_path.write_text(json.dumps(sim_rep_data, indent=2), encoding='utf-8')

    bad_rep_data = json.loads(rel_rep_path.read_text(encoding='utf-8'))
    bad_rep_data['exported_files']['eefp_conformal_strict_pure_ai.pkl']['sha256'] = '0' * 64
    bad_rep_path = sim_dir / 'BAD_REPORT.json'
    bad_rep_path.write_text(json.dumps(bad_rep_data, indent=2), encoding='utf-8')

    p4 = subprocess.run(
        [
            sys.executable, '-B', str(eval_py), '--in-repo-only', '--limit-per-file', '100',
            '--artifact-mode', 'trained', '--eefp-model', str(sim_pkl), '--eefp-report', str(bad_rep_path),
            '--out', str(out / 'neg4'),
        ],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    msg4 = (p4.stdout + '\n' + p4.stderr).strip()
    rec('neg_eval_trained_report_sha_mismatch', p4.returncode != 0 and 'sha-256 mismatch' in msg4.lower(), f'rc={p4.returncode}')

    # 5. Positive: end-to-end eval in --artifact-mode trained on distinct sim_art path (limit=100)
    extracted_here = _ensure_t4_present()
    try:
        ev_out = out / 'pos_eval_trained'
        p5 = subprocess.run(
            [
                sys.executable, '-B', str(eval_py),
                '--in-repo-only', '--limit-per-file', '100', '--workers', '2',
                '--artifact-mode', 'trained',
                '--eefp-model', str(sim_pkl),
                '--eefp-report', str(sim_rep_path),
                '--out', str(ev_out),
            ],
            cwd=str(REPO_ROOT), capture_output=True, text=True,
        )
        ev_json = ev_out / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
        ok5 = (p5.returncode == 0) and ev_json.is_file()
        detail5 = f'rc={p5.returncode}'
        if ok5:
            ev = json.loads(ev_json.read_text(encoding='utf-8'))
            exp_pkl_sha = _sha256(sim_pkl)
            ok5 = (
                ev.get('artifact_mode') == 'trained'
                and Path(ev.get('eefp_artifact_path', '')).resolve() == sim_pkl.resolve()
                and Path(ev.get('eefp_artifact_path', '')).resolve() != rel_pkl.resolve()
                and ev.get('eefp_artifact_sha256') == exp_pkl_sha
                and len(ev.get('eefp_verified_onnx_sha256', {})) == 2
            )
            detail5 = f"mode={ev.get('artifact_mode')} path_distinct={Path(ev.get('eefp_artifact_path', '')).resolve() != rel_pkl.resolve()}"
        rec('pos_eval_trained_records_path_and_hashes', ok5, detail5)

        if ev_json.is_file():
            pv_ok = subprocess.run(
                [sys.executable, '-B', str(ver_py), '--json', str(ev_json), '--expected-artifact-mode', 'trained', '--expected-eefp-report', str(sim_rep_path)],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            rec('pos_verify_expected_trained', pv_ok.returncode == 0, pv_ok.stdout.strip())

            pv_wrong = subprocess.run(
                [sys.executable, '-B', str(ver_py), '--json', str(ev_json), '--expected-artifact-mode', 'release'],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            rec('neg_verify_trained_json_as_release_rejected', pv_wrong.returncode != 0 and 'artifact_mode mismatch' in pv_wrong.stdout, f'rc={pv_wrong.returncode}')
    finally:
        if extracted_here:
            shutil.rmtree(REPO_ROOT / 'outputs' / 't4_blind_8h_data', ignore_errors=True)
            out_root = REPO_ROOT / 'outputs'
            if out_root.is_dir() and not any(out_root.iterdir()):
                out_root.rmdir()

    # 6. Confirm release PKL untouched
    rec('release_pkl_untouched', _sha256(rel_pkl) == rel_pkl_sha_before, rel_pkl_sha_before[:16])

    n_pass = sum(1 for c in checks if c['passed'])
    n_fail = len(checks) - n_pass
    rep = {
        'schema': 'eval_artifact_mode_verify_v1',
        'total_checks': len(checks),
        'passed': n_pass,
        'failed': n_fail,
        'checks': checks,
    }
    (out / 'EVAL_ARTIFACT_MODE_VERIFY.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    if n_fail:
        print(f'[FAIL] verify_eval_artifact_mode.py: {n_fail}/{len(checks)} FAILED', flush=True)
        return 1
    print(f'[PASS] verify_eval_artifact_mode.py: {n_pass}/{len(checks)} checks PASSED', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
