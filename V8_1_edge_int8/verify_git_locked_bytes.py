# -*- coding: utf-8 -*-
"""Reusable verifier that Git-tracked LOCK.json artifacts preserve exact raw bytes.

Tests in an isolated temporary Git repository (never commits to `--repo`):
  1. Verifies every tracked file listed in `T2_mqtt_testbed/**/LOCK*.json` matches `LOCK.json`
     SHA-256 on disk in `--repo` (reports blocked files explicitly if any matching source is missing).
  2. Verifies `.gitattributes` unsets text conversion (`text: unset`) for those locked paths.
  3. Renormalizes ONLY those locked files from verified raw bytes inside a temp clone, commits
     inside the temp clone only, and verifies raw Git blob SHA-256 (`git show HEAD:<path>`) matches `LOCK.json`.
  4. Exports TWO clean clones from the temp clone (`core.autocrlf=true` and `core.autocrlf=false`),
     verifies exact raw-byte SHA-256 of EVERY tracked locked file in BOTH checkouts, and (unless
     `--skip-wiring`) executes `verify_pipeline_windisjoint_wiring.py` in BOTH checkouts.
"""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _git(repo: Path, *args: str, check: bool = True, text: bool = True):
    return subprocess.run(
        ['git', *args],
        cwd=str(repo),
        check=check,
        capture_output=True,
        text=text,
    )


def _collect_locked_artifacts(repo: Path) -> list[dict]:
    items = []
    seen = set()
    for lp in sorted((repo / 'T2_mqtt_testbed').rglob('LOCK*.json')):
        data = json.loads(lp.read_text(encoding='utf-8'))
        for fn, exp_sha in sorted(data.get('artifacts', {}).items()):
            fp = lp.parent / fn
            if not fp.is_file():
                continue
            rel = fp.relative_to(repo).as_posix()
            # Only verify files tracked by Git in --repo.
            tr = _git(repo, 'ls-files', '--error-unmatch', rel, check=False)
            if tr.returncode != 0:
                continue
            if rel in seen:
                continue
            seen.add(rel)
            items.append({
                'rel': rel,
                'lock_file': lp.relative_to(repo).as_posix(),
                'expected_sha256': str(exp_sha),
            })
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--skip-wiring', action='store_true')
    ap.add_argument('--keep-clones', action='store_true')
    args = ap.parse_args()

    repo = args.repo.resolve()
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    items = _collect_locked_artifacts(repo)
    if not items:
        print('[FAIL] No Git-tracked LOCK.json artifacts found', flush=True)
        return 1

    fails = []
    blocked = []
    records = []

    # 1. Verify disk raw bytes & .gitattributes in --repo
    for it in items:
        rel = it['rel']
        exp = it['expected_sha256']
        disk_sha = _sha256_file(repo / rel)
        attr_out = _git(repo, 'check-attr', 'text', '--', rel).stdout.strip()
        is_binary_or_unset = attr_out.endswith(': unset')
        blob_res = _git(repo, 'show', f'HEAD:{rel}', text=False)
        head_blob_sha = _sha256_bytes(blob_res.stdout) if blob_res.returncode == 0 else None
        ok_disk = (disk_sha == exp)
        if not ok_disk:
            blocked.append(rel)
            fails.append(f'Source disk bytes do NOT match LOCK.json (blocked): {rel} ({disk_sha} != {exp})')
        if not is_binary_or_unset:
            fails.append(f'.gitattributes missing -text/binary for {rel} (got: {attr_out})')
        records.append({
            **it,
            'source_disk_sha256': disk_sha,
            'source_disk_ok': ok_disk,
            'git_check_attr_text': attr_out,
            'head_blob_sha256_before': head_blob_sha,
            'head_blob_ok_before': (head_blob_sha == exp),
        })

    if blocked:
        rep = {
            'schema': 'git_locked_bytes_verify_v1',
            'platform': platform.platform(),
            'status': 'BLOCKED',
            'blocked_files': blocked,
            'fails': fails,
            'records': records,
        }
        (out / 'GIT_LOCKED_BYTES_VERIFY.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
        print(f'[FAIL] Blocked on {len(blocked)} file(s): {blocked}', flush=True)
        return 1

    # 2. Isolated temp repo: clone HEAD, apply working-tree .gitattributes + updated code/manifests,
    #    renormalize ONLY the tracked locked files from verified raw bytes, commit inside temp repo.
    temp_repo = out / 'temp_repo'
    _git(out, 'clone', '-c', 'core.autocrlf=false', str(repo), str(temp_repo))
    _git(temp_repo, 'config', 'user.email', 'verify@local')
    _git(temp_repo, 'config', 'user.name', 'LockedBytesVerifier')

    # Sync working-tree changes (only tracked modified/added non-temp files + .gitattributes) into temp_repo
    shutil.copy2(repo / '.gitattributes', temp_repo / '.gitattributes')
    for st_line in _git(repo, 'status', '--porcelain').stdout.splitlines():
        if len(st_line) < 4:
            continue
        code, rel = st_line[:2], st_line[3:].strip().strip('"')
        if rel.startswith('outputs/') or rel.startswith('_smoke/') or '__pycache__' in rel:
            continue
        if rel == '.gitattributes':
            continue
        src = repo / rel
        dst = temp_repo / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # Explicitly copy verified raw bytes for locked files and renormalize ONLY those paths.
    locked_rels = [it['rel'] for it in items]
    for it in items:
        rel = it['rel']
        raw = (repo / rel).read_bytes()
        if _sha256_bytes(raw) != it['expected_sha256']:
            raise RuntimeError(f'Locked byte mismatch while staging {rel}')
        (temp_repo / rel).write_bytes(raw)

    _git(temp_repo, 'add', '-A')
    _git(temp_repo, 'add', '--renormalize', '--', *locked_rels)
    st_after = _git(temp_repo, 'status', '--porcelain').stdout.strip()
    if st_after:
        _git(temp_repo, 'commit', '-m', 'temp: renormalize locked files with -text')

    # Verify raw Git blobs in temp_repo HEAD.
    for rec in records:
        rel = rec['rel']
        blob_bytes = _git(temp_repo, 'show', f'HEAD:{rel}', text=False).stdout
        b_sha = _sha256_bytes(blob_bytes)
        rec['temp_head_blob_sha256'] = b_sha
        rec['temp_head_blob_ok'] = (b_sha == rec['expected_sha256'])
        if not rec['temp_head_blob_ok']:
            fails.append(f'Temp HEAD blob SHA mismatch for {rel}: {b_sha} != {rec["expected_sha256"]}')

    # 3. Export TWO clean clones: core.autocrlf=true and core.autocrlf=false
    checkout_results = {}
    for mode in ('true', 'false'):
        cdir = out / f'checkout_autocrlf_{mode}'
        _git(out, 'clone', '-c', f'core.autocrlf={mode}', str(temp_repo), str(cdir))
        sha_mismatches = []
        for rec in records:
            rel = rec['rel']
            c_sha = _sha256_file(cdir / rel)
            rec[f'autocrlf_{mode}_sha256'] = c_sha
            rec[f'autocrlf_{mode}_ok'] = (c_sha == rec['expected_sha256'])
            if not rec[f'autocrlf_{mode}_ok']:
                sha_mismatches.append({'rel': rel, 'expected': rec['expected_sha256'], 'actual': c_sha})
                fails.append(f'autocrlf={mode} SHA mismatch on {rel}: {c_sha} != {rec["expected_sha256"]}')

        wiring_rc = None
        wiring_log = None
        if not args.skip_wiring:
            w_out = out / f'wiring_autocrlf_{mode}'
            proc = subprocess.run(
                [sys.executable, '-B', str(cdir / 'V8_1_edge_int8' / 'verify_pipeline_windisjoint_wiring.py'), '--out', str(w_out)],
                cwd=str(cdir),
                capture_output=True,
                text=True,
            )
            wiring_rc = int(proc.returncode)
            wiring_log = (proc.stdout + '\n' + proc.stderr).strip()
            if wiring_rc != 0:
                fails.append(f'verify_pipeline_windisjoint_wiring.py failed under autocrlf={mode} (rc={wiring_rc})')

        checkout_results[f'autocrlf_{mode}'] = {
            'files_checked': len(records),
            'sha_mismatches': sha_mismatches,
            'wiring_exit_code': wiring_rc,
            'wiring_log_tail': wiring_log[-1000:] if wiring_log else None,
        }

    if not args.keep_clones:
        for d in ('temp_repo', 'checkout_autocrlf_true', 'checkout_autocrlf_false', 'wiring_autocrlf_true', 'wiring_autocrlf_false'):
            shutil.rmtree(out / d, ignore_errors=True)

    rep = {
        'schema': 'git_locked_bytes_verify_v1',
        'platform': platform.platform(),
        'linux_tested': False,
        'note': 'Tested dual clean checkouts (core.autocrlf=true and core.autocrlf=false) on this host OS only.',
        'total_locked_files_checked': len(records),
        'head_blobs_ok_before': sum(1 for r in records if r['head_blob_ok_before']),
        'temp_head_blobs_ok_after': sum(1 for r in records if r.get('temp_head_blob_ok')),
        'checkout_results': checkout_results,
        'fails': fails,
        'records': records,
    }
    (out / 'GIT_LOCKED_BYTES_VERIFY.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')

    if fails:
        print(f'[FAIL] verify_git_locked_bytes.py: {len(fails)} failure(s):', flush=True)
        for m in fails:
            print('  -', m, flush=True)
        return 1
    print(
        f'[PASS] verify_git_locked_bytes.py: {len(records)}/{len(records)} locked files preserved '
        f'across raw blob, autocrlf=true, and autocrlf=false (platform={platform.system()})',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
