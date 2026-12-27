# -*- coding: utf-8 -*-
"""Deterministic verifier for Raspberry Pi 4 Group C receipts (supports bare GitHub clone fallback)."""
import argparse
import json
import math
import sys
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EDGE_ROOT.parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))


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

    # Regression guard 1 (MAJOR-02): canonical _exit_bucket parity across PC and Pi evaluators
    from exit_bucket_utils import canonical_exit_bucket
    from eval_rpi4_v853_benchmark import _exit_bucket as pi_exit_bucket
    from eval_v853_unified_suite import _exit_bucket as pc_exit_bucket
    sample_scorers = [
        'eefp_exit1_normal', 'eefp_exit1_attack', 'mqtt_quality_predecoder',
        'eefp_exit2_normal', 'eefp_exit2_attack',
        'diversity_early_normal', 'diversity_mqtt_recheck', 'diversity_full_normal',
        'vae_full', 'mqtt_behavior_context',
    ]
    for sc in sample_scorers:
        c = canonical_exit_bucket(sc)
        assert pi_exit_bucket(sc) == c, f'Pi _exit_bucket mismatch for {sc}'
        assert pc_exit_bucket(sc) == c, f'PC _exit_bucket mismatch for {sc}'

    # Regression guard 2 (MAJOR-01): rpi4_live_capture_eval.py measures pre-queue reader rate & renames dequeue rate
    live_src = (EDGE_ROOT / 'rpi4_live_capture_eval.py').read_text(encoding='utf-8')
    for req_key in ('reader_arrival_rates', 'dequeue_rates', 'processed_pkt_ts_rates', 'reader_per_sec_ts'):
        assert req_key in live_src, f'Missing {req_key} in rpi4_live_capture_eval.py'

    # Regression guard 3: deterministic methodology audit receipt matches exact numbers
    ma_p = _resolve(
        'outputs/rpi4_group_c/RPI4_GROUP_C_METHODOLOGY_AUDIT.json',
        'reports/receipts/RPI4_GROUP_C_METHODOLOGY_AUDIT.json',
    )
    ma = json.loads(ma_p.read_text(encoding='utf-8'))
    m1 = ma['major_01_live_rate_audit']
    m2 = ma['major_02_exit_bucket_audit']
    assert m1['peak_dequeue_rate_1s'] == 1699, f'Unexpected peak_dequeue_rate_1s: {m1["peak_dequeue_rate_1s"]}'
    assert m1['processed_pkt_ts_peak_1s'] == 6495, f'Unexpected processed_pkt_ts_peak_1s: {m1["processed_pkt_ts_peak_1s"]}'
    assert abs(m1['queue_drop_pct'] - 37.7787) < 0.01, f'Unexpected queue_drop_pct: {m1["queue_drop_pct"]}'
    assert m2['live_predictions_scorer_diff']['total_shifted'] == 806, f'Unexpected total_shifted: {m2["live_predictions_scorer_diff"]}'
    assert m2['t4_blind_8h_comparison']['fp32']['overall_cm_exact_match'] is True
    assert m2['t4_blind_8h_comparison']['int8_ptq_mixed']['overall_cm_exact_match'] is True
    assert m2['t3_blind_status'] == 'VERIFIED_CANONICAL_ON_PI4'
    m1_v2 = ma['major_01_v2_prequeue_rerun']
    assert m1_v2['status'] == 'MEASURED_PREQUEUE_ON_PI4'

    # Regression guard 5: live 31-min v2 receipt with true pre-queue reader_arrival_rates
    l2_p = _resolve(
        'outputs/rpi4_group_c/live_30min_v853_fp32_v2/LIVE_CAPTURE_REPORT.json',
        'reports/receipts/LIVE_CAPTURE_30MIN_V2_REPORT.json',
    )
    a2_p = _resolve(
        'outputs/rpi4_group_c/live_30min_v853_fp32_v2/LIVE_30MIN_PHASE_AUDIT.json',
        'reports/receipts/LIVE_30MIN_V2_PHASE_AUDIT.json',
    )
    l2 = json.loads(l2_p.read_text(encoding='utf-8'))
    a2 = json.loads(a2_p.read_text(encoding='utf-8'))
    assert l2['elapsed_seconds'] >= 1800.0
    assert l2['packets_ingested'] == l2['packets_emitted']
    assert l2['reader_packets'] == l2['packets_ingested'] + l2['queue_dropped_packets']
    assert l2['telemetry_after']['throttled'] == '0x0'
    assert l2['mosquitto_after']['running'] is True
    assert l2['reader_arrival_rates']['pkt_ts_peak_1s'] >= l2['processed_pkt_ts_rates']['peak_1s_pkt_s']
    assert l2['reader_arrival_rates']['wall_peak_1s'] > l2['dequeue_rates']['peak_dequeue_rate_1s']
    for atk in ('connect_flood', 'mqtt_malformed_fuzz', 'udp_flood_portscan', 'publish_flood'):
        assert a2['phases'][atk]['alert_rate'] > 0.90

    # Regression guard 4: canonical t3_blind v2 Pi 4 rerun receipt matches v1 predictions SHA-256 bit-for-bit
    t3v2_p = _resolve(
        'outputs/rpi4_group_c/t3_canonical_v2/RPI4_V853_BENCHMARK.json',
        'reports/receipts/RPI4_V853_T3_CANONICAL_V2.json',
    )
    t3v2 = json.loads(t3v2_p.read_text(encoding='utf-8'))
    assert t3v2.get('exit_bucket_schema') == 'canonical_v1'
    t3v2_cfgs = t3v2['datasets']['t3_blind']['configs']
    for prec in ('fp32', 'int8_ptq_mixed'):
        r1 = t3[prec]
        r2 = t3v2_cfgs[prec]
        _check_cm(r2, 1069467, f't3_blind_v2:{prec}')
        assert r2['telemetry_after']['throttled'] == '0x0'
        assert r2['predictions_csv_sha256'] == r1['predictions_csv_sha256'], f't3_blind v2 SHA mismatch for {prec}'
        pe2 = r2['per_exit_scorer']
        assert sum(pe2[k]['scored_packets'] for k in ('exit_1', 'exit_2', 'exit_3')) == 1069467
        assert sum(pe2[k]['fp'] for k in ('exit_1', 'exit_2', 'exit_3')) == r2['fp']
        assert sum(pe2[k]['tn'] for k in ('exit_1', 'exit_2', 'exit_3')) == r2['tn']

    print(
        f'[VERIFY RPI4-GROUP-C ALL PASS] '
        f't4_FP32={t4["fp32"]["f1"]*100:.3f}%/{t4["fp32"]["fpr"]*100:.3f}% ({t4["fp32"]["throughput_pkt_s"]:.1f}pps) | '
        f't3_FP32={t3v2_cfgs["fp32"]["f1"]*100:.3f}%/{t3v2_cfgs["fp32"]["fpr"]*100:.3f}% '
        f'E2={t3v2_cfgs["fp32"]["per_exit_scorer"]["exit_2"]["fpr"]*100:.2f}% '
        f'(SHA=exact, {t3v2_cfgs["fp32"]["throughput_pkt_s"]:.1f}pps) | '
        f'live={l["elapsed_seconds"]:.1f}s kdrop={l["tcpdump_stats"]["packets_dropped_by_kernel"]} '
        f'qdrop={l["queue_dropped_packets"]} ({m1["queue_drop_pct"]:.2f}%) '
        f'dq_peak={m1["peak_dequeue_rate_1s"]}pps pkt_ts_peak={m1["processed_pkt_ts_peak_1s"]}pps '
        f'bucket_parity=10/10 live_shifted={m2["live_predictions_scorer_diff"]["total_shifted"]} '
        f'wall_p50={rwl["all_packets"]["p50_s"]:.2f}s/max={rwl["all_packets"]["max_s"]:.2f}s'
    )


if __name__ == '__main__':
    main()
