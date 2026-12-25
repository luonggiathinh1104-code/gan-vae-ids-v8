# -*- coding: utf-8 -*-
"""Verifier for Flow-Length Distribution & SOC Threshold Ablation."""
import argparse
import json
import math
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
DEFAULT_JSON = EDGE_ROOT / 'outputs' / 'soc_flow_length_ablation' / 'SOC_FLOW_LENGTH_ABLATION.json'
SOC_REF_JSON = EDGE_ROOT / 'outputs' / 'soc_flow_correlator_eval' / 'SOC_FLOW_CORRELATOR_REPORT.json'
EXP13_REF_JSON = EDGE_ROOT / 'outputs' / 'exp_1_3_eval' / 'EXP_1_3_REPORT.json'


def _check_cm(m: dict, tag: str):
    tp, fp, tn, fn = m['tp'], m['fp'], m['tn'], m['fn']
    assert m['total'] == tp + fp + tn + fn, f'{tag}: total mismatch'
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    for k, v in (('f1', f1), ('recall', rec), ('fpr', fpr), ('mcc', mcc)):
        assert abs(m[k] - v) < 1e-9, f'{tag}: {k} mismatch'


def _check_hist(h: dict, tag: str):
    s = h['len_1'] + h['len_2'] + h['len_3_4'] + h['len_5_9'] + h['len_ge_10']
    assert s == h['total'], f'{tag}: histogram sum {s} != {h["total"]}'


def _resolve_ref(explicit: Path, primary: Path, fallback: Path, label: str) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f'Missing {label}: {explicit}')
        return explicit
    if primary.is_file():
        return primary
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f'Missing {label}; tried {primary} and {fallback}')


def _resolve_default_report(explicit: Path) -> Path:
    if explicit is not None:
        return explicit
    cands = [
        DEFAULT_JSON,
        EDGE_ROOT.parent / 'reports' / 'receipts' / 'SOC_FLOW_LENGTH_ABLATION.json',
    ]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f'Missing SOC_FLOW_LENGTH_ABLATION.json; tried {[str(c) for c in cands]}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, default=None)
    p.add_argument('--soc-ref', type=Path, default=None)
    p.add_argument('--exp13-ref', type=Path, default=None)
    args = p.parse_args()

    rep_path = _resolve_default_report(args.report).resolve()
    rep = json.loads(rep_path.read_text(encoding='utf-8'))
    soc_ref_path = _resolve_ref(args.soc_ref, SOC_REF_JSON, rep_path.parent / 'SOC_FLOW_CORRELATOR_REPORT.json', 'SOC_FLOW_CORRELATOR_REPORT.json')
    exp13_ref_path = _resolve_ref(args.exp13_ref, EXP13_REF_JSON, rep_path.parent / 'EXP_1_3_REPORT.json', 'EXP_1_3_REPORT.json')
    ref_soc = {r['name']: r for r in json.loads(soc_ref_path.read_text(encoding='utf-8'))['runs']}
    ref_e13 = json.loads(exp13_ref_path.read_text(encoding='utf-8'))['configs']['v853_at_v2_q8_0']['flow_5tuple_soc_causal_v2']

    runs = {r['name']: r for r in rep['runs']}
    assert len(runs) == 7, f'Expected 7 runs, got {len(runs)}'

    for rn, r in runs.items():
        for vn, vd in r['views'].items():
            for hk, hv in vd['histograms'].items():
                _check_hist(hv, f'{rn}/{vn}/{hk}')
            assert vd['histograms']['all_flows']['total'] == r['total_flows']
            assert vd['histograms']['attack_flows']['total'] + vd['histograms']['benign_flows']['total'] == r['total_flows']
            for cfg, m in vd['rules'].items():
                _check_cm(m, f'{rn}/{vn}/{cfg}')

            # Cross-check exact integer parity against locked reference reports
            if rn in ref_soc and vn in ref_soc[rn]['views']:
                rm_ref = ref_soc[rn]['views'][vn]['rules']['causal_proto_rate_soc_v2']
                rm_got = vd['rules']['soc_v2_default']
                for k in ('tp', 'fp', 'tn', 'fn'):
                    assert rm_got[k] == rm_ref[k], f'{rn}/{vn} parity mismatch {k}: {rm_got[k]} != {rm_ref[k]}'
            elif rn == 'exp13_v853_q8_0':
                rm_got = vd['rules']['soc_v2_default']
                for k in ('tp', 'fp', 'tn', 'fn'):
                    assert rm_got[k] == ref_e13[k], f'exp13 parity mismatch {k}: {rm_got[k]} != {ref_e13[k]}'

    ed = runs['4ds_edge_q8_0']['views']['official_4ds']['histograms']['attack_flows']
    id20 = runs['4ds_mqtt_ids2020_260k_q8_0']['views']['official_4ds']['histograms']['attack_flows']
    print(
        f'[VERIFY SOC-LEN ALL PASS] 7 runs | histogram sums=OK | exact SOC v2 parity=OK | '
        f'Edge atk <5pkt={ed["pct_lt_5"]:.2f}% ({ed["len_1"]+ed["len_2"]+ed["len_3_4"]:,}/{ed["total"]:,}) | '
        f'IDS2020 atk <5pkt={id20["pct_lt_5"]:.2f}% ({id20["len_1"]+id20["len_2"]+id20["len_3_4"]:,}/{id20["total"]:,})',
        flush=True,
    )


if __name__ == '__main__':
    main()
