# -*- coding: utf-8 -*-
"""Automated verifier for RPI4_EXIT2_REDUCED_AB.json.

Validates:
  - Schema, canonical_v1 exit buckets, ARM64 Pi 4 host, throttled == 0x0
  - Exact integer confusion-matrix recomputation of F1, FPR, Precision, Recall, MCC, Balanced Accuracy
    for overall AND every exit bucket (`exit_1`, `exit_2`, `exit_3`)
  - Four-way tracing sum parity & `eefp_exit2_total == 0` in Reduced mode
  - Cross-host parity of `Full` against locked Pi 4 receipts:
      * `RPI4_V853_T3_CANONICAL_V2.json` (`t3_blind`)
      * `RPI4_V853_BENCHMARK.json` (`t4_blind_8h`)
"""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
WS_ROOT = EDGE_ROOT.parent.parent.parent
_LOCAL_RECEIPTS = EDGE_ROOT.parent / 'reports' / 'receipts'
RECEIPTS = _LOCAL_RECEIPTS if _LOCAL_RECEIPTS.is_dir() else (WS_ROOT / 'GAN_VAE_IDS_V8_GitHub' / 'reports' / 'receipts')
DEFAULT_JSON = EDGE_ROOT / 'outputs' / 'rpi4_exit2_reduced_ab' / 'RPI4_EXIT2_REDUCED_AB.json'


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
    fails = []
    checks = 0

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
    chk(rep.get('schema') == 'rpi4_exit2_reduced_ab_v1', f"Bad schema: {rep.get('schema')}")
    chk(rep.get('exit_bucket_schema') == 'canonical_v1', f"Bad exit_bucket_schema: {rep.get('exit_bucket_schema')}")
    host = str(rep.get('hardware_host', ''))
    chk('aarch64' in host or 'Ras4' in host, f'Expected ARM64/Ras4 host, got {host!r}')
    is_full = int(rep.get('limit_per_file', 0)) == 0

    expected_counts = {'t3_blind': 1069467, 't4_blind_8h': 1237447}
    for ds_name in ('t3_blind', 't4_blind_8h'):
        chk(ds_name in rep['datasets'], f'Missing dataset: {ds_name}')
        if ds_name not in rep['datasets']:
            continue
        ds = rep['datasets'][ds_name]
        f_rep = ds['full']['representative']
        r_rep = ds['reduced']['representative']

        if is_full:
            chk(f_rep['total_packets'] == expected_counts[ds_name], f"{ds_name} full total != {expected_counts[ds_name]}: {f_rep['total_packets']}")
            chk(r_rep['total_packets'] == expected_counts[ds_name], f"{ds_name} reduced total != {expected_counts[ds_name]}: {r_rep['total_packets']}")

        chk(r_rep['eefp_exit2_total'] == 0, f"{ds_name} reduced eefp_exit2_total != 0: {r_rep['eefp_exit2_total']}")
        for lbl, rec_obj in [('full', f_rep), ('reduced', r_rep)]:
            thr = rec_obj.get('telemetry_after', {}).get('throttled')
            chk(thr in ('0x0', None), f'{ds_name} {lbl} throttled={thr}')
            rc = _recompute(rec_obj['tp'], rec_obj['fp'], rec_obj['tn'], rec_obj['fn'])
            for k, v in rc.items():
                chk(abs(rec_obj[k] - v) < 1e-6, f'{ds_name} {lbl} {k} mismatch: {rec_obj[k]} != {v}')
            ex_sum = 0
            for ek in ('exit_1', 'exit_2', 'exit_3'):
                pe = rec_obj['per_exit_scorer'][ek]
                ex_sum += pe['total_packets_all']
                rce = _recompute(pe['tp'], pe['fp'], pe['tn'], pe['fn'])
                for k, v in rce.items():
                    chk(abs(pe[k] - v) < 1e-6, f'{ds_name} {lbl} {ek} {k} mismatch: {pe[k]} != {v}')
            chk(ex_sum == rec_obj['total_packets'], f'{ds_name} {lbl} exit bucket sum mismatch: {ex_sum} != {rec_obj["total_packets"]}')

        for scope, fw in ds['four_way_tracing'].items():
            s4 = fw['both_correct'] + fw['exit2_wrong_off_right'] + fw['exit2_right_off_wrong'] + fw['both_wrong']
            chk(s4 == fw['count'], f'{ds_name} 4-way sum mismatch on {scope}: {s4} != {fw["count"]}')

    if is_full:
        t3_ref = json.loads((RECEIPTS / 'RPI4_V853_T3_CANONICAL_V2.json').read_text(encoding='utf-8'))['datasets']['t3_blind']['configs']['fp32']
        t4_ref = json.loads((RECEIPTS / 'RPI4_V853_BENCHMARK.json').read_text(encoding='utf-8'))['datasets']['t4_blind_8h']['configs']['fp32']
        for ds_name, ref in [('t3_blind', t3_ref), ('t4_blind_8h', t4_ref)]:
            if ds_name in rep['datasets']:
                f_rep = rep['datasets'][ds_name]['full']['representative']
                for k in ('tp', 'fp', 'tn', 'fn', 'decoder_forward_rows_total'):
                    chk(f_rep[k] == ref[k], f'{ds_name} full cross-parity {k}: {f_rep[k]} != ref {ref[k]}')

    if fails:
        print(f'[FAIL] {json_path.name}: {len(fails)}/{checks} FAILED:')
        for m in fails:
            print('  -', m)
        return 1
    print(f'[PASS] {json_path.name}: {checks}/{checks} checks PASSED (full={is_full})')
    return 0


def main():
    ap = argparse.ArgumentParser(description='Verify RPI4_EXIT2_REDUCED_AB.json')
    ap.add_argument('--json', type=Path, default=DEFAULT_JSON)
    args = ap.parse_args()
    sys.exit(verify(args.json))


if __name__ == '__main__':
    main()
