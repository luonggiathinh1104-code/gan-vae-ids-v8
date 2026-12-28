# -*- coding: utf-8 -*-
"""Reusable regression verifier separating release vs trained EEFP verification (A3).

Runs in an isolated temporary clone of `--repo` (never modifies `--repo` runtime):
  1. Records SHA-256 of ALL release bundle files in Edge & Exp BEFORE `train-t3`.
  2. Runs `python -B run_pipeline.py --stage train-t3` inside the isolated clone.
  3. Verifies release Edge & Exp bundles are 100% byte-for-byte unchanged after `train-t3`.
  4. Positive release check (`verify_eefp_strict_pure_ai_clean6.py --mode release` &
     `verify_pipeline_windisjoint_wiring.py --mode release`) -> PASS.
  5. Positive trained check (`--mode trained --json <trained_rep> --artifact-dir <trained_art>`) -> PASS.
  6. Negative cross-check 1: release receipt `--json` paired with trained `--artifact-dir` -> MUST FAIL
     on `.pkl` SHA-256 mismatch (never skips byte hash even if loaded values match!).
  7. Negative cross-check 2: `--mode trained` without explicit `--json`/`--artifact-dir` -> MUST FAIL (no fallback).
  8. Reports loaded-value equality vs raw-byte SHA-256 equality separately.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _snapshot_dir(d: Path) -> dict[str, str]:
    return {
        fp.relative_to(d).as_posix(): _sha256(fp)
        for fp in sorted(d.rglob('*'))
        if fp.is_file()
    }


def _diff_pkl_values(a, b, prefix: str = '') -> list[str]:
    if type(a) is not type(b):
        return [f'{prefix}: type {type(a).__name__} != {type(b).__name__}']
    if isinstance(a, dict):
        diffs = []
        if set(a.keys()) != set(b.keys()):
            diffs.append(f'{prefix}: keys {sorted(a.keys())} != {sorted(b.keys())}')
        for k in sorted(set(a.keys()) & set(b.keys())):
            diffs.extend(_diff_pkl_values(a[k], b[k], f'{prefix}.{k}' if prefix else str(k)))
        return diffs
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return [f'{prefix}: len {len(a)} != {len(b)}']
        diffs = []
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(_diff_pkl_values(x, y, f'{prefix}[{i}]'))
        return diffs
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return [f'{prefix}: ndarray shape/dtype {a.shape}/{a.dtype} != {b.shape}/{b.dtype}']
        if not np.array_equal(a, b, equal_nan=(a.dtype.kind == 'f')):
            return [f'{prefix}: ndarray values differ']
        return []
    if isinstance(a, float):
        if a != b and not (np.isnan(a) and np.isnan(b)):
            return [f'{prefix}: float {a!r} != {b!r}']
        return []
    if a != b:
        return [f'{prefix}: {a!r} != {b!r}']
    return []


def _copy_repo_for_test(repo: Path, dst: Path):
    subprocess.run(
        ['git', 'clone', '-c', 'core.autocrlf=true', str(repo), str(dst)],
        check=True,
        capture_output=True,
        text=True,
    )
    # Overlay current working-tree modifications/untracked code files (excluding outputs/_smoke/__pycache__)
    st = subprocess.run(['git', 'status', '--porcelain'], cwd=str(repo), check=True, capture_output=True, text=True)
    for line in st.stdout.splitlines():
        if len(line) < 4:
            continue
        rel = line[3:].strip().strip('"')
        if rel.startswith('outputs/') or rel.startswith('_smoke/') or '__pycache__' in rel:
            continue
        src = repo / rel
        target = dst / rel
        if src.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--keep-clone', action='store_true')
    args = ap.parse_args()

    repo = args.repo.resolve()
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    iso = out / 'isolated_repo'
    _copy_repo_for_test(repo, iso)

    edge_art_rel = Path('V8_1_edge_int8/runtime/artifacts/eefp_strict_pure_ai')
    exp_art_rel = Path('V8_1Exp/runtime/artifacts/eefp_strict_pure_ai')
    rel_edge_before = _snapshot_dir(iso / edge_art_rel)
    rel_exp_before = _snapshot_dir(iso / exp_art_rel)

    checks = []

    def rec(name: str, ok: bool, detail: str = ''):
        checks.append({'name': name, 'passed': bool(ok), 'detail': detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f' — {detail}' if detail else ''), flush=True)

    # 1. Run train-t3 inside isolated copy (default must NOT overwrite release runtime).
    p_train = subprocess.run(
        [sys.executable, '-B', 'run_pipeline.py', '--stage', 'train-t3'],
        cwd=str(iso),
        capture_output=True,
        text=True,
    )
    rec('train_t3_isolated_succeeded', p_train.returncode == 0, f'rc={p_train.returncode}')
    if p_train.returncode != 0:
        print(p_train.stdout[-2000:], flush=True)
        print(p_train.stderr[-2000:], flush=True)

    # 2. Assert release bundles untouched byte-for-byte
    rel_edge_after = _snapshot_dir(iso / edge_art_rel)
    rel_exp_after = _snapshot_dir(iso / exp_art_rel)
    rec('release_edge_unchanged_after_train', rel_edge_before == rel_edge_after, f'files={len(rel_edge_after)}')
    rec('release_exp_unchanged_after_train', rel_exp_before == rel_exp_after, f'files={len(rel_exp_after)}')

    trained_dir = iso / 'outputs' / 'eefp_strict_pure_ai_clean6_trained'
    trained_rep = trained_dir / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
    trained_art = trained_dir / 'artifact'
    release_rep = iso / 'reports' / 'receipts' / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
    verify_script = iso / 'V8_1_edge_int8' / 'verify_eefp_strict_pure_ai_clean6.py'
    wiring_script = iso / 'V8_1_edge_int8' / 'verify_pipeline_windisjoint_wiring.py'

    # 3. Positive release checks
    p_rel = subprocess.run([sys.executable, '-B', str(verify_script), '--mode', 'release'], cwd=str(iso), capture_output=True, text=True)
    rec('positive_release_verifier', p_rel.returncode == 0, p_rel.stdout.strip())
    p_rel_w = subprocess.run(
        [sys.executable, '-B', str(wiring_script), '--mode', 'release', '--out', str(out / 'w_rel')],
        cwd=str(iso), capture_output=True, text=True,
    )
    rec('positive_release_wiring', p_rel_w.returncode == 0, p_rel_w.stdout.strip().splitlines()[-1] if p_rel_w.stdout.strip() else '')

    # 4. Positive trained checks
    p_tr = subprocess.run(
        [sys.executable, '-B', str(verify_script), '--mode', 'trained', '--json', str(trained_rep), '--artifact-dir', str(trained_art)],
        cwd=str(iso), capture_output=True, text=True,
    )
    rec('positive_trained_verifier', p_tr.returncode == 0, p_tr.stdout.strip())
    p_tr_w = subprocess.run(
        [sys.executable, '-B', str(wiring_script), '--mode', 'trained', '--json', str(trained_rep), '--artifact-dir', str(trained_art), '--out', str(out / 'w_tr')],
        cwd=str(iso), capture_output=True, text=True,
    )
    rec('positive_trained_wiring', p_tr_w.returncode == 0, p_tr_w.stdout.strip().splitlines()[-1] if p_tr_w.stdout.strip() else '')

    # 5. Compare value equality vs byte equality between release and trained pkl/ONNX
    byte_comparison = {}
    trained_after = _snapshot_dir(trained_art)
    for rel_k in sorted(set(rel_edge_before) | set(trained_after)):
        r_sha = rel_edge_before.get(rel_k)
        t_sha = trained_after.get(rel_k)
        byte_comparison[rel_k] = {'release_sha256': r_sha, 'trained_sha256': t_sha, 'bytes_equal': (r_sha == t_sha)}

    sys.path.insert(0, str(iso / 'V8_1_edge_int8'))
    from runtime.io.portable_io import load_portable
    val_diffs = _diff_pkl_values(
        load_portable(iso / edge_art_rel / 'eefp_conformal_strict_pure_ai.pkl'),
        load_portable(trained_art / 'eefp_conformal_strict_pure_ai.pkl'),
    )
    values_equal = (len(val_diffs) == 0)

    # 6. Negative cross-check 1: release receipt paired with trained artifact dir
    p_cross = subprocess.run(
        [sys.executable, '-B', str(verify_script), '--mode', 'trained', '--json', str(release_rep), '--artifact-dir', str(trained_art)],
        cwd=str(iso), capture_output=True, text=True,
    )
    pkl_bytes_equal = bool(byte_comparison['eefp_conformal_strict_pure_ai.pkl']['bytes_equal'])
    if not pkl_bytes_equal:
        rec(
            'negative_cross_run_release_json_vs_trained_art',
            p_cross.returncode != 0 and 'SHA-256 mismatch' in p_cross.stdout,
            f'rc={p_cross.returncode} output={p_cross.stdout.strip()[:240]}',
        )
    else:
        # Also verify deterministically with a mutated receipt hash so mismatch rejection is always exercised.
        bad_rep = json.loads(release_rep.read_text(encoding='utf-8'))
        bad_rep['exported_files']['eefp_conformal_strict_pure_ai.pkl']['sha256'] = '0' * 64
        bad_rep_p = out / 'bad_other_run_receipt.json'
        bad_rep_p.write_text(json.dumps(bad_rep, indent=2), encoding='utf-8')
        p_bad = subprocess.run(
            [sys.executable, '-B', str(verify_script), '--mode', 'trained', '--json', str(bad_rep_p), '--artifact-dir', str(trained_art)],
            cwd=str(iso), capture_output=True, text=True,
        )
        rec(
            'negative_cross_run_distinct_receipt_hash',
            p_bad.returncode != 0 and 'SHA-256 mismatch' in p_bad.stdout,
            f'pkl_bytes_equal_this_run=True; synthetic mismatch rc={p_bad.returncode}',
        )

    # 7. Negative cross-check 2: --mode trained without explicit --json/--artifact-dir
    p_noargs = subprocess.run(
        [sys.executable, '-B', str(verify_script), '--mode', 'trained'],
        cwd=str(iso), capture_output=True, text=True,
    )
    rec('negative_trained_mode_missing_args_verifier', p_noargs.returncode != 0, f'rc={p_noargs.returncode}')
    p_noargs_w = subprocess.run(
        [sys.executable, '-B', str(wiring_script), '--mode', 'trained'],
        cwd=str(iso), capture_output=True, text=True,
    )
    rec('negative_trained_mode_missing_args_wiring', p_noargs_w.returncode != 0, f'rc={p_noargs_w.returncode}')

    # 8. End-to-end eval-v853-strict --artifact-mode trained (limit=100) using genuinely retrained bundle
    p_eval_tr = subprocess.run(
        [
            sys.executable, '-B', 'run_pipeline.py',
            '--stage', 'eval-v853-strict',
            '--artifact-mode', 'trained',
            '--eval-limit-per-file', '100',
        ],
        cwd=str(iso), capture_output=True, text=True,
    )
    eval_tr_dir = iso / 'outputs' / 'eval_v853_strict_windisjoint_trained'
    eval_rel_dir = iso / 'outputs' / 'eval_v853_strict_windisjoint'
    eval_tr_json = eval_tr_dir / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
    ok_eval_tr = (p_eval_tr.returncode == 0) and eval_tr_json.is_file() and (not eval_rel_dir.exists())
    detail_eval_tr = f'rc={p_eval_tr.returncode} release_dir_exists={eval_rel_dir.exists()}'
    if ok_eval_tr:
        ev = json.loads(eval_tr_json.read_text(encoding='utf-8'))
        tr_pkl_sha = byte_comparison['eefp_conformal_strict_pure_ai.pkl']['trained_sha256']
        rel_pkl_sha = byte_comparison['eefp_conformal_strict_pure_ai.pkl']['release_sha256']
        ok_eval_tr = (
            ev.get('artifact_mode') == 'trained'
            and ev.get('eefp_artifact_sha256') == tr_pkl_sha
            and Path(ev.get('eefp_artifact_path', '')).resolve() == (trained_art / 'eefp_conformal_strict_pure_ai.pkl').resolve()
            and (pkl_bytes_equal or ev.get('eefp_artifact_sha256') != rel_pkl_sha)
        )
        detail_eval_tr = (
            f"mode={ev.get('artifact_mode')} sha12={str(ev.get('eefp_artifact_sha256'))[:12]} "
            f"distinct_from_release={ev.get('eefp_artifact_sha256') != rel_pkl_sha}"
        )
    rec('eval_v853_strict_trained_isolated_e2e', ok_eval_tr, detail_eval_tr)
    if not ok_eval_tr and p_eval_tr.returncode != 0:
        print(p_eval_tr.stdout[-1500:], flush=True)
        print(p_eval_tr.stderr[-1500:], flush=True)

    if not args.keep_clone:
        shutil.rmtree(iso, ignore_errors=True)
        shutil.rmtree(out / 'w_rel', ignore_errors=True)
        shutil.rmtree(out / 'w_tr', ignore_errors=True)

    n_pass = sum(1 for c in checks if c['passed'])
    n_fail = len(checks) - n_pass
    rep = {
        'schema': 'release_vs_trained_split_verify_v1',
        'total_checks': len(checks),
        'passed': n_pass,
        'failed': n_fail,
        'pkl_values_equal': values_equal,
        'pkl_value_diffs': val_diffs,
        'pkl_bytes_equal': pkl_bytes_equal,
        'byte_comparison': byte_comparison,
        'checks': checks,
    }
    (out / 'RELEASE_VS_TRAINED_SPLIT_VERIFY.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    if n_fail:
        print(f'[FAIL] verify_release_vs_trained_split.py: {n_fail}/{len(checks)} FAILED', flush=True)
        return 1
    print(f'[PASS] verify_release_vs_trained_split.py: {n_pass}/{len(checks)} checks PASSED (pkl_values_equal={values_equal}, pkl_bytes_equal={pkl_bytes_equal})', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
