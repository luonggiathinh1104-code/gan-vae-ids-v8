# -*- coding: utf-8 -*-
"""Deterministic verification suite for `CausalSocFlowCorrelator` v2 and benchmark outputs.

Checks:
  1. AST zero-hardcoded-IP and zero-hardcoded-port contract on `soc_flow_correlator.py`.
  2. Deterministic unit tests (low-rate UDP beacon, 1-pkt broadcast, high-rate UDP flood,
     2-pkt TCP SYN flood, long benign TCP MQTT with scattered hard alerts, causal monotonicity).
  3. Exact CM arithmetic & 0 leftover `predictions.csv` on `SOC_FLOW_CORRELATOR_REPORT.json`.
"""
import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from soc_flow_correlator import CausalSocFlowCorrelator, evaluate_all_soc_rules

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'soc_flow_correlator_eval'
RECEIPT_DIR = EDGE_ROOT.parent / 'reports' / 'receipts'
FORBIDDEN_PORTS = {1947, 6667, 5353, 1883, 123, 138, 67, 68, 7000}
IP_RE = re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b|::1|fe80::')


def check_ast_zero_hardcoding():
    src = (EDGE_ROOT / 'soc_flow_correlator.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and IP_RE.search(node.value):
                raise AssertionError(f'Forbidden hardcoded IP string in soc_flow_correlator.py: {node.value!r}')
            if isinstance(node.value, int) and node.value in FORBIDDEN_PORTS:
                raise AssertionError(f'Forbidden hardcoded port literal in soc_flow_correlator.py: {node.value}')
    print('[PASS] AST zero-hardcoded-IP & zero-hardcoded-port contract verified')


def check_unit_tests():
    corr = CausalSocFlowCorrelator()

    # 1. Low-rate UDP beacon (0.2 pkt/s, 200 pkts, all alerted) -> 0 FP
    for i in range(200):
        corr.observe('UDP|beacon', 'UDP', 100.0 + i * 5.0, 10, 1, 'midstream_reference', 'not_plain_mqtt')
    assert not corr.decide_completed_flow(corr.flows['UDP|beacon'])
    assert not corr.flows['UDP|beacon'].online_alerted

    # 2. Single-packet UDP broadcast -> 0 FP
    corr.observe('UDP|bcast1', 'UDP', 200.0, 10, 1, 'eefp_exit2_attack', 'not_plain_mqtt')
    assert not corr.decide_completed_flow(corr.flows['UDP|bcast1'])
    assert not corr.flows['UDP|bcast1'].online_alerted

    # 3. High-rate UDP flood (20 pkts in 1.0s) -> 1 TP, latency < 1.0s
    for i in range(20):
        corr.observe('UDP|flood', 'UDP', 300.0 + i * 0.05, 10, 1, 'eefp_exit2_attack', 'not_plain_mqtt')
    uf = corr.flows['UDP|flood']
    assert corr.decide_completed_flow(uf) and uf.online_alerted
    assert (uf.online_first_alert_ts - uf.first_ts) < 1.0

    # 4. 2-packet TCP SYN flood (hard protocol violation) -> 1 TP immediately on pkt #2
    corr.observe('TCP|syn', 'TCP', 400.0, 10, 1, 'mqtt_behavior_context', 'tcp_syn_only')
    assert not corr.flows['TCP|syn'].online_alerted
    corr.observe('TCP|syn', 'TCP', 400.01, 10, 1, 'mqtt_behavior_context', 'tcp_syn_only')
    assert corr.flows['TCP|syn'].online_alerted and corr.decide_completed_flow(corr.flows['TCP|syn'])

    # 5. Long benign TCP MQTT flow (400 pkts, 6 scattered hard alerts, starts in warmup) -> 0 FP
    for i in range(20):
        corr.observe('TCP|long_ben', 'TCP', 10.0 + i, 2, 0, 'eefp_exit1_normal', 'mqtt_valid')
    for i in range(380):
        is_hard = 1 if i in (0, 1, 2, 100, 200, 300) else 0
        corr.observe(
            'TCP|long_ben', 'TCP', 40.0 + i, 10, is_hard,
            'mqtt_behavior_context' if is_hard else 'eefp_exit1_normal',
            'mqtt_valid',
        )
    assert not corr.decide_completed_flow(corr.flows['TCP|long_ben'])
    assert not corr.flows['TCP|long_ben'].online_alerted

    # 6. Causal monotonicity check: prefix alert stays True forever once triggered
    c2 = CausalSocFlowCorrelator()
    latched_at = None
    for i in range(25):
        a = c2.observe('UDP|mono', 'UDP', 500.0 + i * 0.1, 10, 1 if i < 12 else 0, 'physical_reference', 'not_plain_mqtt')
        if a and latched_at is None:
            latched_at = i
        if latched_at is not None:
            assert a is True, 'Causal online latch reverted from True to False!'
    assert latched_at == 9, f'Expected UDP flood latch at pkt idx 9, got {latched_at}'

    # Attach labels and verify evaluate_all_soc_rules math
    corr.flows['UDP|flood'].y_true = 1
    corr.flows['UDP|flood'].attack_type = 'udp_flood'
    corr.flows['TCP|syn'].y_true = 1
    corr.flows['TCP|syn'].attack_type = 'tcp_syn'
    res = evaluate_all_soc_rules(corr, corr.flows.values(), benign_hours=1.0)
    m = res['rules']['causal_proto_rate_soc_v2']
    assert (m['tp'], m['fp'], m['tn'], m['fn']) == (2, 0, 3, 0)
    assert abs(m['f1'] - 1.0) < 1e-9 and abs(m['fpr']) < 1e-9
    print('[PASS] All 6 deterministic unit tests passed (0 FP on beacons/bcasts/long TCP, 2/2 TP on floods/SYN)')


def _check_cm(m: dict, expected_n: int, label: str):
    tp, fp, tn, fn = m['tp'], m['fp'], m['tn'], m['fn']
    for k, v in (('tp', tp), ('fp', fp), ('tn', tn), ('fn', fn)):
        assert isinstance(v, int) and v >= 0, f'{label}.{k}={v}'
    assert tp + fp + tn + fn == expected_n, f'{label}: {tp+fp+tn+fn} != {expected_n}'
    rec = (tp / (tp + fn)) if (tp + fn) else 0.0
    tnr = (tn / (tn + fp)) if (tn + fp) else 0.0
    f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) else 0.0
    bal = 0.5 * (rec + tnr)
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    for k, exp in (('recall', rec), ('f1', f1), ('fpr', fpr), ('balanced_accuracy', bal), ('mcc', mcc)):
        assert abs(float(m[k]) - exp) <= 1e-6, f'{label}.{k}: {m[k]} != {exp}'


def check_report(out_dir: Path):
    jp = out_dir / 'SOC_FLOW_CORRELATOR_REPORT.json'
    mp = out_dir / 'SOC_FLOW_CORRELATOR_REPORT.md'
    if not jp.is_file() and out_dir == DEFAULT_OUT and (RECEIPT_DIR / 'SOC_FLOW_CORRELATOR_REPORT.json').is_file():
        jp = RECEIPT_DIR / 'SOC_FLOW_CORRELATOR_REPORT.json'
        mp = RECEIPT_DIR / 'SOC_FLOW_CORRELATOR_REPORT.md'
    assert jp.is_file() and mp.is_file(), f'Missing report files in {out_dir}'
    assert not list(out_dir.rglob('predictions.csv')), 'Leftover temporary predictions.csv found!'
    rep = json.loads(jp.read_text(encoding='utf-8'))
    assert rep['correlator_params']['hardcoded_ips'] is False
    assert rep['correlator_params']['hardcoded_ports'] is False
    assert rep['t4_clock_skew_audit']['reclassified_flows'] == 134

    for r in rep['runs']:
        for vname, vd in r['views'].items():
            ntot = int(vd['total_groups'])
            assert ntot == int(r['total_flows'])
            for rname, rm in vd['rules'].items():
                _check_cm(rm, ntot, f"{r['name']}.{vname}.{rname}")
            if r['name'] == 'exp12b_v853_q8_0':
                v2 = vd['rules']['causal_proto_rate_soc_v2']
                old = vd['rules']['suppress_w1_w5_sustained_5pkt_50pct']
                assert v2['fp'] < old['fp'], f"Expected Exp 1.2b v2 FP ({v2['fp']}) < old ({old['fp']})"
            if r['name'] == 't4_v852_t3_q8_0' and vname == 'locked_tol_0_25s':
                v2 = vd['rules']['causal_proto_rate_soc_v2']
                old = vd['rules']['suppress_w1_w5_sustained_5pkt_50pct']
                assert v2['benign_phase_fp_groups'] <= old['benign_phase_fp_groups']

    print(f'[VERIFY SOC CORRELATOR ALL PASS] runs={len(rep["runs"])} | 0 leftover CSV | CM parity=OK', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--unit-only', action='store_true')
    args = ap.parse_args()

    check_ast_zero_hardcoding()
    check_unit_tests()
    if not args.unit_only:
        check_report(args.out)


if __name__ == '__main__':
    main()
