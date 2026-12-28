# -*- coding: utf-8 -*-
"""Automated verifier for V853_STRICT_PURE_AI_CLEAN_EEFP.json."""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
_LOCAL_WD = EDGE_ROOT / 'outputs' / 'v853_strict_pure_ai_windisjoint_eefp' / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
_LOCAL_JSON = EDGE_ROOT / 'outputs' / 'v853_strict_pure_ai_clean_eefp' / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
_REPO_JSON = EDGE_ROOT.parent / 'reports' / 'receipts' / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
DEFAULT_JSON = _LOCAL_WD if _LOCAL_WD.is_file() else (_LOCAL_JSON if _LOCAL_JSON.is_file() else _REPO_JSON)
FORBIDDEN = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}
BENIGN_HELPER_EXACT = {'session_quality_packet_control', 'empty_push_source', 'rtp_prior_reference'}
ARTIFACT_VER = 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227'


def _is_benign_helper(sc: str) -> bool:
    return sc in BENIGN_HELPER_EXACT or (sc.startswith('benign_') and sc.endswith('_profile'))


def _recompute(tp: int, fp: int, tn: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / d if d else 0.0
    return dict(precision=prec, recall=rec, f1=f1, fpr=fpr, balanced_accuracy=0.5 * (rec + tnr), mcc=mcc)


def verify(json_path: Path, expected_artifact_mode: str = None, expected_eefp_report: Path = None) -> int:
    fails, checks = [], 0

    def chk(cond: bool, msg: str):
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(msg)

    chk(json_path.is_file(), f'Missing JSON: {json_path}')
    if not json_path.is_file():
        print('[FAIL]', fails[-1])
        return 1
    rep = json.loads(json_path.read_text(encoding='utf-8'))
    is_full = int(rep.get('limit_per_file', 0)) == 0
    chk(rep.get('eefp_artifact_version') == ARTIFACT_VER, f'Bad artifact version: {rep.get("eefp_artifact_version")}')

    check_art_meta = ('artifact_mode' in rep) or (expected_artifact_mode is not None) or (expected_eefp_report is not None)
    top_pkl_sha = None
    top_onnx_sha = None
    if check_art_meta:
        amode = rep.get('artifact_mode')
        chk(amode in ('release', 'trained'), f'Invalid or missing artifact_mode: {amode!r}')
        if expected_artifact_mode is not None:
            chk(amode == expected_artifact_mode, f'artifact_mode mismatch: {amode!r} != {expected_artifact_mode!r}')
        top_pkl_sha = rep.get('eefp_artifact_sha256')
        top_onnx_sha = rep.get('eefp_verified_onnx_sha256')
        chk(bool(top_pkl_sha), 'Missing top-level eefp_artifact_sha256')
        chk(isinstance(top_onnx_sha, dict) and len(top_onnx_sha) == 2, 'Missing top-level eefp_verified_onnx_sha256 (2 FP32 heads)')
        if expected_eefp_report is not None:
            chk(expected_eefp_report.is_file(), f'Missing expected EEFP report: {expected_eefp_report}')
            if expected_eefp_report.is_file():
                exp_rep = json.loads(expected_eefp_report.read_text(encoding='utf-8'))
                exported = exp_rep.get('exported_files', {})
                chk(
                    top_pkl_sha == exported.get('eefp_conformal_strict_pure_ai.pkl', {}).get('sha256'),
                    f'eefp_artifact_sha256 mismatch vs report {expected_eefp_report.name}',
                )
                for rk in ('models/fp32/eefp_exit1_conformal.onnx', 'models/fp32/eefp_exit2_conformal.onnx'):
                    chk(
                        (top_onnx_sha or {}).get(rk) == exported.get(rk, {}).get('sha256'),
                        f'eefp_verified_onnx_sha256 mismatch for {rk} vs report {expected_eefp_report.name}',
                    )

    def _check_entry(tag: str, r: dict, check_ver: bool = True):
        rc = _recompute(r['tp'], r['fp'], r['tn'], r['fn'])
        for k, v in rc.items():
            chk(abs(r[k] - v) < 1e-6, f'{tag} {k} mismatch')
        chk(r['windows_pure_ai_true'] == r['windows_total'], f'{tag} pure_ai window mismatch')
        chk(r['windows_strict_pure_ai_true'] == r['windows_total'], f'{tag} strict_pure_ai window mismatch')
        if check_ver:
            chk(r.get('eefp_artifact_version') == ARTIFACT_VER, f'{tag} eefp version mismatch')
            if check_art_meta:
                chk(r.get('eefp_artifact_sha256') == top_pkl_sha, f'{tag} eefp_artifact_sha256 mismatch')
                chk(r.get('eefp_verified_onnx_sha256') == top_onnx_sha, f'{tag} eefp_verified_onnx_sha256 mismatch')
        for s in FORBIDDEN:
            chk(r['scorer_counts'].get(s, 0) == 0, f'{tag} forbidden attack scorer {s}')
        for sc, cnt in r['scorer_counts'].items():
            if _is_benign_helper(sc):
                chk(cnt == 0, f'{tag} forbidden benign helper {sc}: {cnt}')

    for dk in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        chk(dk in rep['four_ds']['per_dataset'], f'Missing 4DS {dk}')
        _check_entry(f'4DS/{dk}', rep['four_ds']['per_dataset'][dk])

    po = rep['four_ds']['pooled']
    prc = _recompute(po['tp'], po['fp'], po['tn'], po['fn'])
    for k, v in prc.items():
        chk(abs(po[k] - v) < 1e-6, f'4DS pooled {k} mismatch')
    if is_full:
        chk(po['total_packets'] == 1243801, f'4DS pooled total != 1243801: {po["total_packets"]}')

    in_repo_only = bool(rep.get('in_repo_only', False))
    req_lan = ('exp_1_3', 't4_blind_8h') if in_repo_only else ('exp_1_1b', 'exp_1_2b', 'exp_1_3', 't4_blind_8h')
    for lk in req_lan:
        chk(lk in rep['lan_suites'], f'Missing LAN {lk}')
        if lk in rep['lan_suites']:
            _check_entry(f'LAN/{lk}', rep['lan_suites'][lk])

    ab = rep.get('t4_ee_ablation', {})
    for ak, cv in [('no_ee', False), ('strict_clean_eefp_full', True), ('strict_clean_eefp_no_exit2', True)]:
        chk(ak in ab, f'Missing ablation {ak}')
        if ak in ab:
            _check_entry(f'AB/{ak}', ab[ak], check_ver=cv)

    pa = rep.get('preserve_source_ablation')
    chk(pa is not None, 'Missing preserve_source_ablation')
    if pa:
        _check_entry('PRESERVE/exp_1_3_on', pa['exp_1_3_on'])
        _check_entry('PRESERVE/exp_1_3_off', pa['exp_1_3_off'])
        chk(pa['delta_fp'] == pa['exp_1_3_off']['fp'] - pa['exp_1_3_on']['fp'], 'preserve delta_fp mismatch')
        chk(pa['delta_fn'] == pa['exp_1_3_off']['fn'] - pa['exp_1_3_on']['fn'], 'preserve delta_fn mismatch')

    if fails:
        print(f'[FAIL] {json_path.name}: {len(fails)}/{checks} FAILED:')
        for m in fails:
            print('  -', m)
        return 1
    print(f'[PASS] {json_path.name}: {checks}/{checks} checks PASSED (full={is_full})')
    return 0


def main():
    ap = argparse.ArgumentParser(description='Verify V853_STRICT_PURE_AI_CLEAN_EEFP.json')
    ap.add_argument('--json', type=Path, default=DEFAULT_JSON)
    ap.add_argument('--expected-artifact-mode', choices=['release', 'trained'], default=None)
    ap.add_argument('--expected-eefp-report', type=Path, default=None)
    args = ap.parse_args()
    sys.exit(verify(args.json, args.expected_artifact_mode, args.expected_eefp_report))


if __name__ == '__main__':
    main()
