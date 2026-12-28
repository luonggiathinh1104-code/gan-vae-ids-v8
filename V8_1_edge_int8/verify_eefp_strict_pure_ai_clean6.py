# -*- coding: utf-8 -*-
"""Independent verifier for Clean-6Split Strict Pure-AI EEFP training & exported artifacts."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
_LOCAL_REPORT = EDGE_ROOT / 'outputs' / 'eefp_strict_pure_ai_clean6' / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
_REPO_REPORT = EDGE_ROOT.parent / 'reports' / 'receipts' / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
DEFAULT_JSON = _LOCAL_REPORT if _LOCAL_REPORT.is_file() else _REPO_REPORT
INSTALLED_DIR = EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai'


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def verify(json_path: Path, artifact_dir: Path = INSTALLED_DIR) -> int:
    fails, checks = [], 0

    def chk(cond: bool, msg: str):
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(msg)

    chk(json_path.is_file(), f'Missing report JSON: {json_path}')
    if not json_path.is_file():
        print('[FAIL]', fails[-1])
        return 1
    rep = json.loads(json_path.read_text(encoding='utf-8'))

    chk(rep.get('version') == 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227', f'Unexpected version: {rep.get("version")}')
    chk(rep.get('attack_labels_used') is False, 'attack_labels_used must be False')
    chk(rep.get('strict_pure_ai_trained') is True, 'strict_pure_ai_trained must be True')
    chk(rep.get('six_split_disjoint') is True, 'six_split_disjoint must be True')
    chk(rep.get('window_disjoint') is True, 'window_disjoint must be True')
    chk(int(rep.get('shared_windows_total', -1)) == 0, f'shared_windows_total != 0: {rep.get("shared_windows_total")}')
    pb = rep.get('per_boundary_shared_windows', {})
    chk(len(pb) == 5, f'Expected 5 boundaries in per_boundary_shared_windows, got {len(pb)}')
    for bk, bv in pb.items():
        chk(int(bv) == 0, f'Shared windows at boundary {bk}: {bv}')
    sc_aud = rep.get('split_conformal_holdout_audit', [])
    chk(len(sc_aud) >= 1, 'Missing split_conformal_holdout_audit')
    if sc_aud:
        for req_k in ('exit1_neg_pred_pval_le_alpha_rate', 'exit2_neg_pred_pval_le_alpha_rate',
                      'exit1_all_benign_pval_le_alpha_rate', 'exit2_all_benign_pval_le_alpha_rate',
                      'exit2_benign_pos_pred_count', 'exit2_benign_pos_pass_pval_count'):
            chk(req_k in sc_aud[0], f'Missing Conformal audit key {req_k}')
    chk('simulated_exit_benign_fpr' in rep, 'Missing simulated_exit_benign_fpr')

    cp = rep.get('cache_purity', {})
    chk(int(cp.get('total_dev_rows', -1)) == 140000, f'total_dev_rows != 140000: {cp.get("total_dev_rows")}')
    chk(int(cp.get('definite_attack_rows_in_cache', -1)) == 0, f'definite_attack_rows_in_cache != 0')
    for col in ('unsupported', 'behavior_bad', 'protocol_error'):
        chk(float(cp.get('rule_feature_cols_max_abs', {}).get(col, 1.0)) == 0.0, f'Non-zero rule feature col {col}')

    ov = rep.get('pairwise_overlap', {})
    chk(len(ov) == 15, f'Expected 15 pairwise slice overlaps, got {len(ov)}')
    for k, v in ov.items():
        chk(int(v) == 0, f'Slice overlap {k}={v} != 0')

    cd = rep.get('collection_diagnostics')
    if cd is not None:
        chk(int(cd.get('forbidden_attack_rule_rows', -1)) == 0, 'Forbidden attack-rule rows during collection')
        chk(int(cd.get('forbidden_benign_helper_rows', -1)) == 0, 'Forbidden benign-helper rows during collection')
        chk(int(cd.get('windows_strict_pure_ai_true', -1)) == int(cd.get('windows_total', -2)),
            'Not all collection windows had strict_pure_ai=True')

    for rel, meta in rep.get('exported_files', {}).items():
        fp = artifact_dir / rel
        chk(fp.is_file(), f'Missing installed artifact file: {fp}')
        if fp.is_file():
            chk(int(fp.stat().st_size) == int(meta['bytes']), f'Size mismatch on {rel}')
            chk(_sha256(fp) == meta['sha256'], f'SHA-256 mismatch on {rel}')

    # Verify co-located MANIFEST.json matches exported_files exactly
    man_path = artifact_dir / 'MANIFEST.json'
    chk(man_path.is_file(), f'Missing MANIFEST.json in {artifact_dir}')
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding='utf-8'))
        chk(man.get('schema') == 'eefp_bundle_manifest_v1', f'Invalid MANIFEST.json schema: {man.get("schema")}')
        chk(man.get('version') == rep.get('version'), f'MANIFEST.json version mismatch: {man.get("version")} != {rep.get("version")}')
        mfiles = man.get('files', {})
        for rel, meta in rep.get('exported_files', {}).items():
            m_ent = mfiles.get(rel)
            chk(m_ent is not None, f'MANIFEST.json missing entry {rel}')
            if m_ent is not None:
                chk(int(m_ent.get('bytes', -1)) == int(meta['bytes']), f'MANIFEST.json bytes mismatch on {rel}')
                chk(m_ent.get('sha256') == meta['sha256'], f'MANIFEST.json SHA-256 mismatch on {rel}')

    # Verify pickle metadata directly
    pkl = artifact_dir / 'eefp_conformal_strict_pure_ai.pkl'
    if pkl.is_file():
        if str(EDGE_ROOT) not in sys.path:
            sys.path.insert(0, str(EDGE_ROOT))
        from runtime.io.portable_io import load_portable
        art = load_portable(pkl)
        chk(art.get('attack_labels_used') is False, 'pkl attack_labels_used != False')
        chk(art.get('strict_pure_ai_trained') is True, 'pkl strict_pure_ai_trained != True')
        chk(art.get('window_disjoint') is True, 'pkl window_disjoint != True')
        chk(int(art.get('shared_windows_total', -1)) == 0, 'pkl shared_windows_total != 0')
        chk(int(art.get('definite_attack_rows_in_cache', -1)) == 0, 'pkl definite_attack_rows_in_cache != 0')
        chk(art.get('version') == 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227', 'pkl version mismatch')

    if fails:
        print(f'[FAIL] {json_path.name}: {len(fails)}/{checks} FAILED:')
        for m in fails:
            print('  -', m)
        return 1
    print(f'[PASS] {json_path.name}: {checks}/{checks} checks PASSED')
    return 0


def main():
    ap = argparse.ArgumentParser(description='Verify Clean-6Split Strict Pure-AI EEFP training & artifacts.')
    ap.add_argument('--mode', choices=['release', 'trained'], default='release',
                    help='release: verify released runtime bundle against release receipt; trained: require explicit --json and --artifact-dir of the same training run (no auto-discovery or fallback)')
    ap.add_argument('--json', type=Path, default=None)
    ap.add_argument('--artifact-dir', type=Path, default=None)
    args = ap.parse_args()
    if args.mode == 'trained':
        if args.json is None or args.artifact_dir is None:
            print('[FAIL] --mode trained requires BOTH explicit --json and --artifact-dir (no silent fallback to release)', flush=True)
            sys.exit(2)
        json_path = args.json
        artifact_dir = args.artifact_dir
    else:
        json_path = DEFAULT_JSON if args.json is None else args.json
        artifact_dir = INSTALLED_DIR if args.artifact_dir is None else args.artifact_dir
    sys.exit(verify(json_path, artifact_dir))


if __name__ == '__main__':
    main()
