# -*- coding: utf-8 -*-
"""Deterministic verifier for P1.4 Isolation Forest v2 OOD analysis (bare GitHub fallback)."""
import argparse
import json
import math
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _resolve() -> Path:
    p1 = EDGE_ROOT / 'outputs' / 'p14_isolation_forest_ood' / 'P14_ISOLATION_FOREST_OOD.json'
    if p1.is_file():
        return p1
    p2 = REPO_ROOT / 'reports' / 'receipts' / 'P14_ISOLATION_FOREST_OOD.json'
    if p2.is_file():
        return p2
    raise FileNotFoundError(f'Missing P1.4 receipt at {p1} or {p2}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', type=Path, default=None)
    args = ap.parse_args()

    jp = args.json or _resolve()
    rep = json.loads(jp.read_text(encoding='utf-8'))
    assert rep['schema'] == 'p14_isolation_forest_ood_v1'
    ds = rep['datasets']
    for name in ('edge', 'mqtt_ids2020_260k', 'gothx_v1', 'mqttset', 't4_blind_8h'):
        d = ds[name]
        assert d['parity_exact_match'] is True
        cm = d['edge_threshold_metrics']
        tp, fp, tn, fn = cm['tp'], cm['fp'], cm['tn'], cm['fn']
        assert tp + fp + tn + fn == d['evaluated_packets']
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        assert abs(f1 - cm['f1']) < 1e-6
        assert abs(fpr - cm['fpr']) < 1e-6
        assert math.isfinite(d['cohen_d']) and 0.0 <= d['roc_auc'] <= 1.0
        or_b = d['oracle_static_ceiling']['oracle_best_f1']
        assert or_b['f1'] >= cm['f1'] - 1e-6, f'{name}: oracle best F1 < deployed F1'

    pa = rep['t4_blind_8h_per_attack']
    assert len(pa) == 8
    assert pa['udp_flood_portscan']['recall'] == 1.0
    assert sum(v['detected'] for v in pa.values()) == ds['t4_blind_8h']['edge_threshold_metrics']['tp']
    assert len(rep['top_shifted_benign_features_vs_edge']) == 4

    print(
        f"[VERIFY P1.4 IF-OOD ALL PASS] "
        f"Edge={ds['edge']['edge_threshold_metrics']['f1']*100:.2f}% "
        f"IDS2020={ds['mqtt_ids2020_260k']['edge_threshold_metrics']['f1']*100:.2f}% "
        f"GothX={ds['gothx_v1']['edge_threshold_metrics']['f1']*100:.2f}% "
        f"MQTTset={ds['mqttset']['edge_threshold_metrics']['f1']*100:.2f}% "
        f"t4_Macro={sum(v['recall'] for v in pa.values())/8*100:.2f}% "
        f"t4_Oracle@5%={(ds['t4_blind_8h']['oracle_static_ceiling']['oracle_f1_at_fpr_le_5pct'] or {}).get('f1', 0)*100:.2f}%"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
