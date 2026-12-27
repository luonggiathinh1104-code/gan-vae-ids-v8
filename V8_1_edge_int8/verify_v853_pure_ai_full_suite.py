# -*- coding: utf-8 -*-
"""Automated verifier for V853_PURE_AI_FULL_SUITE.json."""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
DEFAULT_JSON = EDGE_ROOT / 'outputs' / 'v853_pure_ai_full_suite' / 'V853_PURE_AI_FULL_SUITE.json'
_TT_LOCAL = EDGE_ROOT / 'outputs' / 'v853_pure_ai_3tier' / 'V853_PURE_AI_3TIER.json'
_TT_REPO = EDGE_ROOT.parent / 'reports' / 'receipts' / 'V853_PURE_AI_3TIER.json'
THREE_TIER_JSON = _TT_LOCAL if _TT_LOCAL.is_file() else _TT_REPO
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
    is_strict = (rep.get('mode') == 'strict_pure_ai_zero_attack_rules_zero_benign_helpers')

    for dk in ('mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 'edge'):
        chk(dk in rep['four_ds']['per_dataset'], f'Missing 4DS dataset {dk}')
        r = rep['four_ds']['per_dataset'][dk]
        rc = _recompute(r['tp'], r['fp'], r['tn'], r['fn'])
        for k, v in rc.items():
            chk(abs(r[k] - v) < 1e-6, f'4DS/{dk} {k} mismatch')
        chk(r['windows_pure_ai_true'] == r['windows_total'], f'4DS/{dk} pure_ai window mismatch')
        for s in FORBIDDEN:
            chk(r['scorer_counts'].get(s, 0) == 0, f'4DS/{dk} forbidden rule scorer {s}')
        if is_strict:
            chk(r.get('windows_strict_pure_ai_true') == r['windows_total'], f'4DS/{dk} strict_pure_ai window mismatch')
            for sc, cnt in r['scorer_counts'].items():
                if _is_benign_helper(sc):
                    chk(cnt == 0, f'4DS/{dk} forbidden benign-helper scorer {sc}: {cnt}')

    po = rep['four_ds']['pooled']
    prc = _recompute(po['tp'], po['fp'], po['tn'], po['fn'])
    for k, v in prc.items():
        chk(abs(po[k] - v) < 1e-6, f'4DS pooled {k} mismatch')
    if is_full:
        chk(po['total_packets'] == 1243801, f'4DS pooled total != 1243801: {po["total_packets"]}')

    for lk in ('exp_1_1b', 'exp_1_2b', 'exp_1_3'):
        chk(lk in rep['lan_suites'], f'Missing LAN suite {lk}')
        r = rep['lan_suites'][lk]
        rc = _recompute(r['tp'], r['fp'], r['tn'], r['fn'])
        for k, v in rc.items():
            chk(abs(r[k] - v) < 1e-6, f'LAN/{lk} {k} mismatch')
        chk(r['windows_pure_ai_true'] == r['windows_total'], f'LAN/{lk} pure_ai window mismatch')
        for s in FORBIDDEN:
            chk(r['scorer_counts'].get(s, 0) == 0, f'LAN/{lk} forbidden rule scorer {s}')
        if is_strict:
            chk(r.get('windows_strict_pure_ai_true') == r['windows_total'], f'LAN/{lk} strict_pure_ai window mismatch')
            for sc, cnt in r['scorer_counts'].items():
                if _is_benign_helper(sc):
                    chk(cnt == 0, f'LAN/{lk} forbidden benign-helper scorer {sc}: {cnt}')

    if is_full and THREE_TIER_JSON.is_file():
        tt = json.loads(THREE_TIER_JSON.read_text(encoding='utf-8'))
        tier_key = 'tier3_strict_pure_ai' if is_strict else 'tier2_pure_ai'
        e13_ref = tt['datasets']['exp_1_3']['tiers'][tier_key]
        e13_cur = rep['lan_suites']['exp_1_3']
        chk(e13_cur['predictions_csv_sha256'] == e13_ref['predictions_csv_sha256'],
            f"exp_1_3 {tier_key} SHA mismatch: {e13_cur['predictions_csv_sha256']} != {e13_ref['predictions_csv_sha256']}")
        if 't4_blind_8h' in rep['lan_suites']:
            t4_ref = tt['datasets']['t4_blind_8h']['tiers'][tier_key]
            t4_cur = rep['lan_suites']['t4_blind_8h']
            chk(t4_cur['predictions_csv_sha256'] == t4_ref['predictions_csv_sha256'],
                f"t4_blind_8h {tier_key} SHA mismatch: {t4_cur['predictions_csv_sha256']} != {t4_ref['predictions_csv_sha256']}")

    if fails:
        print(f'[FAIL] {json_path.name}: {len(fails)}/{checks} FAILED:')
        for m in fails:
            print('  -', m)
        return 1
    print(f'[PASS] {json_path.name}: {checks}/{checks} checks PASSED (full={is_full})')
    return 0


def main():
    ap = argparse.ArgumentParser(description='Verify V853_PURE_AI_FULL_SUITE.json')
    ap.add_argument('--json', type=Path, default=DEFAULT_JSON)
    args = ap.parse_args()
    sys.exit(verify(args.json))


if __name__ == '__main__':
    main()
