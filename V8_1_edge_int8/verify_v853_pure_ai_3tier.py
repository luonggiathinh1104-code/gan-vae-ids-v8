# -*- coding: utf-8 -*-
"""Automated verifier for V853_PURE_AI_3TIER.json."""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
WS_ROOT = EDGE_ROOT.parent.parent.parent
_LOCAL_RECEIPTS = EDGE_ROOT.parent / 'reports' / 'receipts'
RECEIPTS = _LOCAL_RECEIPTS if _LOCAL_RECEIPTS.is_dir() else (WS_ROOT / 'GAN_VAE_IDS_V8_GitHub' / 'reports' / 'receipts')
DEFAULT_JSON = EDGE_ROOT / 'outputs' / 'v853_pure_ai_3tier' / 'V853_PURE_AI_3TIER.json'

ATTACK_RULE_SCORERS = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}
BENIGN_HELPER_EXACT = {'session_quality_packet_control', 'empty_push_source', 'rtp_prior_reference'}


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
    vu = json.loads((RECEIPTS / 'V853_UNIFIED_SUITE.json').read_text(encoding='utf-8'))
    refs = {
        'exp_1_3': vu['lan_blind_suites']['exp_1_3']['configs']['v853_fp32'],
        't4_blind_8h': vu['t4_blind_8h']['configs']['v853_fp32'],
    }

    for ds_name in ('exp_1_3', 't4_blind_8h'):
        chk(ds_name in rep['datasets'], f'Missing dataset: {ds_name}')
        if ds_name not in rep['datasets']:
            continue
        tiers = rep['datasets'][ds_name]['tiers']
        for tk in ('tier1_full', 'tier2_pure_ai', 'tier3_strict_pure_ai'):
            chk(tk in tiers, f'{ds_name} missing tier {tk}')
            r = tiers[tk]
            rc = _recompute(r['tp'], r['fp'], r['tn'], r['fn'])
            for k, v in rc.items():
                chk(abs(r[k] - v) < 1e-6, f'{ds_name} {tk} {k} mismatch: {r[k]} != {v}')
            sc_sum = sum(r['scorer_counts'].values())
            chk(sc_sum == r['total_packets'], f'{ds_name} {tk} scorer sum mismatch: {sc_sum} != {r["total_packets"]}')

        t1, t2, t3 = tiers['tier1_full'], tiers['tier2_pure_ai'], tiers['tier3_strict_pure_ai']
        chk(t1['windows_pure_ai_true'] == 0 and t1['windows_strict_pure_ai_true'] == 0,
            f'{ds_name} tier1 has pure_ai/strict flags set')
        chk(t2['windows_pure_ai_true'] == t2['windows_total'] and t2['windows_strict_pure_ai_true'] == 0,
            f'{ds_name} tier2 window flags mismatch')
        chk(t3['windows_pure_ai_true'] == t3['windows_total'] and t3['windows_strict_pure_ai_true'] == t3['windows_total'],
            f'{ds_name} tier3 window flags mismatch')

        for sc in ATTACK_RULE_SCORERS:
            chk(t2['scorer_counts'].get(sc, 0) == 0, f'{ds_name} tier2 forbidden attack-rule scorer {sc}: {t2["scorer_counts"].get(sc, 0)}')
            chk(t3['scorer_counts'].get(sc, 0) == 0, f'{ds_name} tier3 forbidden attack-rule scorer {sc}: {t3["scorer_counts"].get(sc, 0)}')
        for sc, cnt in t3['scorer_counts'].items():
            if sc in BENIGN_HELPER_EXACT or (sc.startswith('benign_') and sc.endswith('_profile')):
                chk(cnt == 0, f'{ds_name} tier3 forbidden benign-helper scorer {sc}: {cnt}')

        if is_full:
            ref = refs[ds_name]
            for k in ('tp', 'fp', 'tn', 'fn', 'decoder_forward_rows_total'):
                chk(t1[k] == ref[k], f'{ds_name} tier1 parity {k}: {t1[k]} != ref {ref[k]}')

    if fails:
        print(f'[FAIL] {json_path.name}: {len(fails)}/{checks} FAILED:')
        for m in fails:
            print('  -', m)
        return 1
    print(f'[PASS] {json_path.name}: {checks}/{checks} checks PASSED (full={is_full})')
    return 0


def main():
    ap = argparse.ArgumentParser(description='Verify V853_PURE_AI_3TIER.json')
    ap.add_argument('--json', type=Path, default=DEFAULT_JSON)
    args = ap.parse_args()
    sys.exit(verify(args.json))


if __name__ == '__main__':
    main()
