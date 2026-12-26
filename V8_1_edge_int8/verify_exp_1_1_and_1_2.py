# -*- coding: utf-8 -*-
"""Strict verification for Exp 1.1 & 1.2 evaluation outputs (non-zero exit on failure)."""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
if str(T2_ROOT) not in sys.path:
    sys.path.insert(0, str(T2_ROOT))

from evaluate_t2_locked import verify_lock

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'exp_1_1_1_2_eval'
DEFAULT_EXP11_LOCK = T2_ROOT / 'exp_1_1_lan_benign_locked'
DEFAULT_EXP12_LOCK = T2_ROOT / 'exp_1_2_interleaved_locked'
DEFAULT_EXP12_LOG = T2_ROOT / 'exp_1_2_attack_logs' / 'attack_log.csv'
REQUIRED_CONFIGS = ('t3_conformal_q8_0', 't3_conformal_fp32', 'no_at_q8_0', 'v853_at_v2_q8_0', 'v853_at_v2_fp32')


def _close(a, b, tol=1e-6, label=''):
    if a is None or b is None:
        assert a is None and b is None, f'{label}: None mismatch ({a} vs {b})'
        return
    assert abs(float(a) - float(b)) <= tol, f'{label}: {a} != {b} (tol={tol})'


def _check_cm(m: dict, expected_n: int, label: str):
    tp, fp, tn, fn = m['tp'], m['fp'], m['tn'], m['fn']
    for k, v in (('tp', tp), ('fp', fp), ('tn', tn), ('fn', fn)):
        assert isinstance(v, int) and v >= 0, f'{label}.{k} invalid: {v}'
    assert tp + fp + tn + fn == expected_n, f'{label}: sum != {expected_n}'
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    tnr = tn / (tn + fp) if (tn + fp) else None
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    bal = 0.5 * ((rec or 0.0) + (tnr or 0.0)) if (rec is not None and tnr is not None) else None
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    _close(m['precision'], prec, label=f'{label}.precision')
    _close(m['recall'], rec, label=f'{label}.recall')
    _close(m['f1'], f1, label=f'{label}.f1')
    _close(m['fpr'], fpr, label=f'{label}.fpr')
    _close(m['balanced_accuracy'], bal, label=f'{label}.balanced_accuracy')
    _close(m['mcc'], mcc, label=f'{label}.mcc')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--exp11-lock', type=Path, default=DEFAULT_EXP11_LOCK)
    p.add_argument('--exp12-lock', type=Path, default=DEFAULT_EXP12_LOCK)
    p.add_argument('--exp12-log', type=Path, default=DEFAULT_EXP12_LOG)
    args = p.parse_args()

    json_path = args.out / 'EXP_1_1_1_2_REPORT.json'
    md_path = args.out / 'EXP_1_1_1_2_REPORT.md'
    receipt_dir = EDGE_ROOT.parent / 'reports' / 'receipts'
    if not json_path.is_file() and args.out == DEFAULT_OUT and (receipt_dir / 'EXP_1_1_1_2_REPORT.json').is_file():
        json_path = receipt_dir / 'EXP_1_1_1_2_REPORT.json'
        md_path = receipt_dir / 'EXP_1_1_1_2_REPORT.md'
    assert json_path.is_file(), f'Missing {json_path}'
    assert md_path.is_file(), f'Missing {md_path}'

    # Zero leftover predictions.csv files
    leftover = list(args.out.rglob('predictions.csv')) if args.out.is_dir() else []
    assert not leftover, f'Leftover temporary predictions.csv found: {leftover}'

    if (args.exp11_lock / 'LOCK.json').is_file() and (args.exp11_lock / 'packet_labels.u8').is_file():
        lock11 = verify_lock(args.exp11_lock, None)
    else:
        cand11 = T2_ROOT / 'exp_1_1b_lan_benign_blind_locked' / 'LOCK.json'
        lock11 = json.loads((cand11 if cand11.is_file() else (args.exp11_lock / 'LOCK.json')).read_text(encoding='utf-8'))
    if (args.exp12_lock / 'LOCK.json').is_file() and (args.exp12_lock / 'packet_labels.u8').is_file():
        lock12 = verify_lock(args.exp12_lock, args.exp12_log)
    else:
        cand12 = T2_ROOT / 'exp_1_2b_interleaved_blind_locked' / 'LOCK.json'
        lock12 = json.loads((cand12 if cand12.is_file() else (args.exp12_lock / 'LOCK.json')).read_text(encoding='utf-8'))
    rep = json.loads(json_path.read_text(encoding='utf-8'))

    # Exp 1.1 checks
    e11 = rep['exp_1_1']
    n11 = int(lock11['total_packets'])
    assert e11['total_packets'] == n11
    assert e11['pcap_sha256'] == lock11['inputs_pcaps'][0]['sha256']
    assert e11['feature_distributions']['n_packets'] == n11
    assert e11['feature_distributions']['n_features'] == 71
    for cname in ('canonical.frame.len', 'canonical.ip.len', 'tcp.window', 'flow.unique_windows'):
        fd = e11['feature_distributions']['features'][cname]
        assert len(fd['lan_benign_p10_p50_p90']) == 3

    for cfg in REQUIRED_CONFIGS:
        assert cfg in e11['configs'], f'Missing Exp 1.1 config {cfg}'
        r = e11['configs'][cfg]
        assert r['tp'] == 0 and r['fn'] == 0
        assert r['fp'] + r['tn'] == n11
        _close(r['overall_fpr'], r['fp'] / n11, label=f'exp11.{cfg}.fpr')
        assert sum(w['packets'] for w in r['per_window']) == n11
        assert sum(w['fp'] for w in r['per_window']) == r['fp']
        assert r['warmup_w1_w5']['packets'] + r['post_warmup_w6_plus']['packets'] == n11
        assert r['warmup_w1_w5']['fp'] + r['post_warmup_w6_plus']['fp'] == r['fp']
        assert sum(v['total_packets'] for v in r['per_exit'].values()) == n11
        assert sum(v['fp'] for v in r['per_exit'].values()) == r['fp']

    # Exp 1.2 checks
    e12 = rep['exp_1_2']
    n12 = int(lock12['total_packets'])
    assert e12['total_packets'] == n12
    assert e12['pcap_sha256'] == lock12['inputs_pcaps'][0]['sha256']
    assert len(e12['attack_type_table']) == 8

    for cfg in REQUIRED_CONFIGS:
        assert cfg in e12['configs'], f'Missing Exp 1.2 config {cfg}'
        r = e12['configs'][cfg]
        _check_cm(r, n12, f'exp12.{cfg}')
        assert len(r['per_attack']) == 8
        assert sum(v['total'] for v in r['per_attack'].values()) == r['tp'] + r['fn']
        assert sum(v['tp'] for v in r['per_attack'].values()) == r['tp']
        macro = sum(v['recall'] for v in r['per_attack'].values()) / 8.0
        _close(r['macro_recall_8'], macro, label=f'exp12.{cfg}.macro_recall_8')
        assert sum(v['total_packets'] for v in r['per_exit'].values()) == n12
        assert sum(v['fp'] for v in r['per_exit'].values()) == r['fp']
        assert sum(v['tp'] for v in r['per_exit'].values()) == r['tp']
        bs = r['benign_phase_split']
        ben_tot = r['fp'] + r['tn']
        assert bs['quiet_gap_all']['benign_packets'] + bs['during_burst']['benign_packets'] == ben_tot
        assert bs['quiet_gap_all']['fp'] + bs['during_burst']['fp'] == r['fp']
        assert (
            bs['pre_first_burst']['benign_packets']
            + bs['inter_burst_gaps']['benign_packets']
            + bs['post_last_burst']['benign_packets']
        ) == bs['quiet_gap_all']['benign_packets']
        assert (
            bs['pre_first_burst']['fp']
            + bs['inter_burst_gaps']['fp']
            + bs['post_last_burst']['fp']
        ) == bs['quiet_gap_all']['fp']
        assert 0.0 <= r['pr_auc'] <= 1.0
        assert 0.0 <= r['roc_auc'] <= 1.0
        _check_cm(r['flow_level']['majority'], r['flow_level']['majority']['total_packets'], f'exp12.{cfg}.flow_maj')
        _check_cm(r['flow_level']['any'], r['flow_level']['any']['total_packets'], f'exp12.{cfg}.flow_any')

    print(
        f'[VERIFY EXP 1.1 & 1.2 ALL PASS] exp11={n11:,} pkts ({len(REQUIRED_CONFIGS)} configs) | '
        f'exp12={n12:,} pkts (8 attacks, {len(REQUIRED_CONFIGS)} configs) | 0 leftover predictions.csv'
    )


if __name__ == '__main__':
    main()
