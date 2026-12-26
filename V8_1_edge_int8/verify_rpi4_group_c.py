# -*- coding: utf-8 -*-
"""Deterministic verifier for Raspberry Pi 4 Group C receipts (supports bare GitHub clone fallback)."""
import argparse
import json
import math
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent


def _resolve(rel_local: str, rel_fallback: str) -> Path:
    p1 = EDGE_ROOT / rel_local
    if p1.is_file():
        return p1
    p2 = REPO_ROOT / rel_fallback
    if p2.is_file():
        return p2
    raise FileNotFoundError(f'Missing receipt at {p1} or {p2}')


def _check_cm(m: dict, expected_n: int, label: str):
    tp, fp, tn, fn = int(m['tp']), int(m['fp']), int(m['tn']), int(m['fn'])
    assert tp + fp + tn + fn == expected_n, f'{label}: sum != {expected_n}'
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    assert abs(f1 - m['f1']) < 1e-6, f'{label}: F1 mismatch'
    assert abs(fpr - m['fpr']) < 1e-6, f'{label}: FPR mismatch'
    assert abs(rec - m['recall']) < 1e-6, f'{label}: Recall mismatch'
    assert abs(mcc - m['mcc']) < 1e-6, f'{label}: MCC mismatch'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bench-json', type=Path, default=None)
    p.add_argument('--live-json', type=Path, default=None)
    p.add_argument('--audit-json', type=Path, default=None)
    args = p.parse_args()

    bp = args.bench_json or _resolve(
        'outputs/rpi4_group_c/v853_bench/RPI4_V853_BENCHMARK.json',
        'reports/receipts/RPI4_V853_BENCHMARK.json',
    )
    lp = args.live_json or _resolve(
        'outputs/rpi4_group_c/live_30min_v853_fp32/LIVE_CAPTURE_REPORT.json',
        'reports/receipts/LIVE_CAPTURE_30MIN_REPORT.json',
    )
    ap = args.audit_json or _resolve(
        'outputs/rpi4_group_c/live_30min_v853_fp32/LIVE_30MIN_PHASE_AUDIT.json',
        'reports/receipts/LIVE_30MIN_PHASE_AUDIT.json',
    )

    b = json.loads(bp.read_text(encoding='utf-8'))
    assert 'aarch64' in b['hardware_host'], f'Expected aarch64 host, got {b["hardware_host"]}'
    t4 = b['datasets']['t4_blind_8h']['configs']
    t3 = b['datasets']['t3_blind']['configs']
    assert t4['fp32']['tp'] == 697777 and t4['fp32']['fp'] == 8506 and t4['fp32']['tn'] == 530736 and t4['fp32']['fn'] == 428
    assert t4['int8_ptq_mixed']['tp'] == 697777 and t4['int8_ptq_mixed']['fp'] == 19866 and t4['int8_ptq_mixed']['tn'] == 519376 and t4['int8_ptq_mixed']['fn'] == 428
    for ds_name, cfgs, n_exp in [('t4_blind_8h', t4, 1237447), ('t3_blind', t3, 1069467)]:
        for prec in ('fp32', 'int8_ptq_mixed'):
            r = cfgs[prec]
            _check_cm(r, n_exp, f'{ds_name}:{prec}')
            assert r['telemetry_after']['throttled'] == '0x0', f'{ds_name}:{prec}: throttled != 0x0'
            pe = r['per_exit_scorer']
            assert sum(pe[k]['scored_packets'] for k in ('exit_1', 'exit_2', 'exit_3')) == n_exp
            assert sum(pe[k]['fp'] for k in ('exit_1', 'exit_2', 'exit_3')) == r['fp']
            assert sum(pe[k]['tn'] for k in ('exit_1', 'exit_2', 'exit_3')) == r['tn']

    l = json.loads(lp.read_text(encoding='utf-8'))
    assert l['elapsed_seconds'] >= 1800.0, f'Live duration < 1800s: {l["elapsed_seconds"]}'
    assert l['packets_ingested'] == l['packets_emitted']
    assert l['reader_packets'] == l['packets_ingested'] + l['queue_dropped_packets']
    assert l['telemetry_after']['throttled'] == '0x0'
    assert l['mosquitto_after']['running'] is True
    rwl = l['real_wall_clock_latency_s']
    assert rwl and rwl['all_packets']['count'] == l['packets_emitted']
    assert math.isfinite(rwl['all_packets']['p50_s']) and rwl['all_packets']['max_s'] >= rwl['all_packets']['p95_s']

    au = json.loads(ap.read_text(encoding='utf-8'))
    assert len(au['attacks_logged']) == 4
    for atk in ('connect_flood', 'mqtt_malformed_fuzz', 'udp_flood_portscan', 'publish_flood'):
        assert au['phases'][atk]['alert_rate'] > 0.90, f'Low live alert rate for {atk}: {au["phases"][atk]}'

    print(
        f'[VERIFY RPI4-GROUP-C ALL PASS] '
        f't4_FP32={t4["fp32"]["f1"]*100:.3f}%/{t4["fp32"]["fpr"]*100:.3f}% ({t4["fp32"]["throughput_pkt_s"]:.1f}pps) | '
        f't3_FP32={t3["fp32"]["f1"]*100:.3f}%/{t3["fp32"]["fpr"]*100:.3f}% ({t3["fp32"]["throughput_pkt_s"]:.1f}pps) | '
        f'live={l["elapsed_seconds"]:.1f}s kdrop={l["tcpdump_stats"]["packets_dropped_by_kernel"]} '
        f'qdrop={l["queue_dropped_packets"]} peak={l["arrival_rates"]["peak_1s_pkt_s"]}pps '
        f'wall_p50={rwl["all_packets"]["p50_s"]:.2f}s/max={rwl["all_packets"]["max_s"]:.2f}s'
    )


if __name__ == '__main__':
    main()
