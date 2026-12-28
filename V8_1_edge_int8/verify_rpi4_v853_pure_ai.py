# -*- coding: utf-8 -*-
"""Automated verifier for RPI4_V853_PURE_AI.json."""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
_RPI_CLEAN_LOCAL = EDGE_ROOT / 'outputs' / 'rpi4_strict_pure_ai_clean_eefp' / 'RPI4_STRICT_PURE_AI_CLEAN_EEFP.json'
_RPI_CLEAN_REPO = EDGE_ROOT.parent / 'reports' / 'receipts' / 'RPI4_STRICT_PURE_AI_CLEAN_EEFP.json'
_RPI_LEGACY_LOCAL = EDGE_ROOT / 'outputs' / 'rpi4_v853_pure_ai' / 'RPI4_V853_PURE_AI.json'
_RPI_LEGACY_REPO = EDGE_ROOT.parent / 'reports' / 'receipts' / 'RPI4_V853_PURE_AI.json'
DEFAULT_JSON = next(
    (p for p in (_RPI_CLEAN_LOCAL, _RPI_CLEAN_REPO, _RPI_LEGACY_LOCAL, _RPI_LEGACY_REPO) if p.is_file()),
    _RPI_CLEAN_LOCAL,
)
_TT_LOCAL = EDGE_ROOT / 'outputs' / 'v853_pure_ai_3tier' / 'V853_PURE_AI_3TIER.json'
_TT_REPO = EDGE_ROOT.parent / 'reports' / 'receipts' / 'V853_PURE_AI_3TIER.json'
THREE_TIER_JSON = _TT_LOCAL if _TT_LOCAL.is_file() else _TT_REPO
_CLEAN_WD = EDGE_ROOT / 'outputs' / 'v853_strict_pure_ai_windisjoint_eefp' / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
_CLEAN_LOCAL = EDGE_ROOT / 'outputs' / 'v853_strict_pure_ai_clean_eefp' / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
_CLEAN_REPO = EDGE_ROOT.parent / 'reports' / 'receipts' / 'V853_STRICT_PURE_AI_CLEAN_EEFP.json'
CLEAN_PC_JSON = _CLEAN_WD if _CLEAN_WD.is_file() else (_CLEAN_LOCAL if _CLEAN_LOCAL.is_file() else _CLEAN_REPO)
FORBIDDEN = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}
BENIGN_HELPER_EXACT = {'session_quality_packet_control', 'empty_push_source', 'rtp_prior_reference'}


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


def verify(json_path: Path) -> int:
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
    is_clean_strict = (rep.get('mode') == 'default_strict_pure_ai_clean6_eefp')
    host = str(rep.get('hardware_host', ''))
    chk('aarch64' in host or 'Ras4' in host, f'Expected ARM64 host, got {host!r}')
    chk(rep.get('exit_bucket_schema') == 'canonical_v1', 'Bad exit_bucket_schema')

    for ds_name, exp_n in [('t3_blind', 1069467), ('t4_blind_8h', 1237447)]:
        chk(ds_name in rep['datasets'], f'Missing dataset {ds_name}')
        if ds_name not in rep['datasets']:
            continue
        r = rep['datasets'][ds_name]
        if is_full:
            chk(r['total_packets'] == exp_n, f'{ds_name} total != {exp_n}')
        chk(r['telemetry_after'].get('throttled') in ('0x0', None), f'{ds_name} throttled != 0x0')
        chk(r['windows_pure_ai_true'] == r['windows_total'], f'{ds_name} pure_ai window mismatch')
        for s in FORBIDDEN:
            chk(r['scorer_counts'].get(s, 0) == 0, f'{ds_name} forbidden scorer {s}')
        if is_clean_strict:
            chk(r.get('eefp_artifact_version') == 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227',
                f'{ds_name} unexpected eefp_artifact_version: {r.get("eefp_artifact_version")}')
            chk(r.get('windows_strict_pure_ai_true') == r['windows_total'],
                f'{ds_name} strict_pure_ai window mismatch')
            for sc, cnt in r['scorer_counts'].items():
                if _is_benign_helper(sc):
                    chk(cnt == 0, f'{ds_name} forbidden benign helper {sc}: {cnt}')
        rc = _recompute(r['tp'], r['fp'], r['tn'], r['fn'])
        for k, v in rc.items():
            chk(abs(r[k] - v) < 1e-6, f'{ds_name} {k} mismatch')

    if is_full and 't4_blind_8h' in rep['datasets']:
        pi_t4 = rep['datasets']['t4_blind_8h']
        if is_clean_strict and CLEAN_PC_JSON.is_file():
            pc_t4 = json.loads(CLEAN_PC_JSON.read_text(encoding='utf-8'))['lan_suites']['t4_blind_8h']
            for k in ('tp', 'fp', 'tn', 'fn', 'decoder_forward_rows_total'):
                chk(pi_t4[k] == pc_t4[k], f't4_blind_8h Pi4 vs PC Strict Clean-EEFP mismatch on {k}: {pi_t4[k]} != {pc_t4[k]}')
        elif (not is_clean_strict) and THREE_TIER_JSON.is_file():
            tt_t4 = json.loads(THREE_TIER_JSON.read_text(encoding='utf-8'))['datasets']['t4_blind_8h']['tiers']['tier2_pure_ai']
            for k in ('tp', 'fp', 'tn', 'fn', 'decoder_forward_rows_total'):
                chk(pi_t4[k] == tt_t4[k], f't4_blind_8h Pi4 vs PC Pure-AI parity mismatch on {k}: {pi_t4[k]} != {tt_t4[k]}')

    if fails:
        print(f'[FAIL] {json_path.name}: {len(fails)}/{checks} FAILED:')
        for m in fails:
            print('  -', m)
        return 1
    print(f'[PASS] {json_path.name}: {checks}/{checks} checks PASSED (full={is_full})')
    return 0


def main():
    ap = argparse.ArgumentParser(description='Verify RPI4_V853_PURE_AI.json')
    ap.add_argument('--json', type=Path, default=DEFAULT_JSON)
    args = ap.parse_args()
    sys.exit(verify(args.json))


if __name__ == '__main__':
    main()
