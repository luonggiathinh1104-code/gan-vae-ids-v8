# -*- coding: utf-8 -*-
"""Deterministic methodology audit for Raspberry Pi 4 Group C receipts (MAJOR-01 & MAJOR-02).

Never modifies original locked receipts. Computes exact audit metrics directly from:
  - `live_predictions.csv` (201,622 rows)
  - `LIVE_CAPTURE_REPORT.json` (31-min live Pi 4 run)
  - `RPI4_V853_BENCHMARK.json` (original Pi 4 v1 receipt)
  - `V853_UNIFIED_SUITE.json` (canonical PC receipt)
"""
import argparse
import collections
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))
from exit_bucket_utils import EXIT_BUCKET_SCHEMA, canonical_exit_bucket


def _legacy_pi_v1_exit_bucket(scorer: str) -> int:
    """Exact replica of buggy pre-fix `eval_rpi4_v853_benchmark.py` v1 bucket function."""
    s = (scorer or '').lower()
    if s.startswith('eefp_exit1'):
        return 0
    if s.startswith('eefp_exit2') or s in ('diversity_exit', 'quality_exit', 'benign_protocol'):
        return 1
    return 2


def _extract_exit_summary(pe: dict) -> dict:
    out = {}
    for k in ('exit_1', 'exit_2', 'exit_3'):
        e = pe[k]
        out[k] = {
            'tp': int(e['tp']), 'fp': int(e['fp']), 'tn': int(e['tn']), 'fn': int(e['fn']),
            'scored_packets': int(e['scored_packets']),
            'fpr': float(e['fpr']),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--live-csv',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'live_30min_v853_fp32' / 'live_predictions.csv',
    )
    ap.add_argument(
        '--live-json',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'live_30min_v853_fp32' / 'LIVE_CAPTURE_REPORT.json',
    )
    ap.add_argument(
        '--pi-bench-json',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'v853_bench' / 'RPI4_V853_BENCHMARK.json',
    )
    ap.add_argument(
        '--pc-unified-json',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'v853_unified_suite' / 'V853_UNIFIED_SUITE.json',
    )
    ap.add_argument(
        '--t3-canonical-json',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 't3_canonical_v2' / 'RPI4_V853_BENCHMARK.json',
    )
    ap.add_argument(
        '--live-v2-json',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'live_30min_v853_fp32_v2' / 'LIVE_CAPTURE_REPORT.json',
    )
    ap.add_argument(
        '--live-v2-audit-json',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'live_30min_v853_fp32_v2' / 'LIVE_30MIN_PHASE_AUDIT.json',
    )
    ap.add_argument(
        '--out',
        type=Path,
        default=EDGE_ROOT / 'outputs' / 'rpi4_group_c' / 'RPI4_GROUP_C_METHODOLOGY_AUDIT.json',
    )
    args = ap.parse_args()

    live_rep = json.loads(args.live_json.read_text(encoding='utf-8'))
    pi_bench = json.loads(args.pi_bench_json.read_text(encoding='utf-8'))
    pc_uni = json.loads(args.pc_unified_json.read_text(encoding='utf-8'))
    t3_can = json.loads(args.t3_canonical_json.read_text(encoding='utf-8'))
    live_v2 = json.loads(args.live_v2_json.read_text(encoding='utf-8'))
    live_v2_aud = json.loads(args.live_v2_audit_json.read_text(encoding='utf-8'))
    assert t3_can.get('exit_bucket_schema') == EXIT_BUCKET_SCHEMA, (
        f'Expected exit_bucket_schema={EXIT_BUCKET_SCHEMA}, got {t3_can.get("exit_bucket_schema")}'
    )

    sec_pkt_ts = collections.Counter()
    sec_emit_wall = collections.Counter()
    shifted_by_scorer = collections.Counter()
    n_rows = 0
    with args.live_csv.open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            n_rows += 1
            sec_pkt_ts[int(float(row['epoch_time']))] += 1
            sec_emit_wall[int(float(row['emitted_wall_epoch']))] += 1
            sc = row['scorer']
            if _legacy_pi_v1_exit_bucket(sc) != canonical_exit_bucket(sc):
                shifted_by_scorer[sc] += 1

    assert n_rows == int(live_rep['packets_emitted']), (
        f'live_predictions.csv row count {n_rows} != packets_emitted {live_rep["packets_emitted"]}'
    )

    reader_pkts = int(live_rep['reader_packets'])
    emitted_pkts = int(live_rep['packets_emitted'])
    qdrop_pkts = int(live_rep['queue_dropped_packets'])
    assert reader_pkts == emitted_pkts + qdrop_pkts, (
        f'reader_packets {reader_pkts} != emitted {emitted_pkts} + qdrop {qdrop_pkts}'
    )

    top5 = [{'epoch_sec': int(s), 'packets': int(c)} for s, c in sec_pkt_ts.most_common(5)]
    top5_wall = [{'epoch_sec': int(s), 'packets': int(c)} for s, c in sec_emit_wall.most_common(5)]
    legacy_peak_dequeue = int(live_rep['arrival_rates']['peak_1s_pkt_s'])

    t4_cmp = {}
    for pi_key, pc_key in (('fp32', 'v853_fp32'), ('int8_ptq_mixed', 'v853_q8_0')):
        pi_c = pi_bench['datasets']['t4_blind_8h']['configs'][pi_key]
        pc_c = pc_uni['t4_blind_8h']['configs'][pc_key]
        cm_match = (
            int(pi_c['tp']) == int(pc_c['tp'])
            and int(pi_c['fp']) == int(pc_c['fp'])
            and int(pi_c['tn']) == int(pc_c['tn'])
            and int(pi_c['fn']) == int(pc_c['fn'])
        )
        eng_match = (
            int(pi_c['engine_exits']['exit_1']) == int(pc_c['engine_exits']['exit_1'])
            and int(pi_c['engine_exits']['exit_2']) == int(pc_c['engine_exits']['exit_2'])
            and int(pi_c['engine_exits']['exit_3']) == int(pc_c['engine_exits']['exit_3'])
        )
        assert cm_match, f'Overall TP/FP/TN/FN mismatch on t4_blind_8h:{pi_key}'
        assert eng_match, f'Engine exits mismatch on t4_blind_8h:{pi_key}'
        t4_cmp[pi_key] = {
            'overall_cm_exact_match': True,
            'engine_exits_exact_match': True,
            'pc_canonical': _extract_exit_summary(pc_c['per_exit_scorer']),
            'pi_v1_legacy': _extract_exit_summary(pi_c['per_exit_scorer']),
        }

    t3_cmp = {}
    for prec in ('fp32', 'int8_ptq_mixed'):
        v1_c = pi_bench['datasets']['t3_blind']['configs'][prec]
        v2_c = t3_can['datasets']['t3_blind']['configs'][prec]
        cm_match = (
            int(v1_c['tp']) == int(v2_c['tp'])
            and int(v1_c['fp']) == int(v2_c['fp'])
            and int(v1_c['tn']) == int(v2_c['tn'])
            and int(v1_c['fn']) == int(v2_c['fn'])
        )
        eng_match = (
            int(v1_c['engine_exits']['exit_1']) == int(v2_c['engine_exits']['exit_1'])
            and int(v1_c['engine_exits']['exit_2']) == int(v2_c['engine_exits']['exit_2'])
            and int(v1_c['engine_exits']['exit_3']) == int(v2_c['engine_exits']['exit_3'])
        )
        sha_match = v1_c['predictions_csv_sha256'] == v2_c['predictions_csv_sha256']
        assert cm_match, f'Overall TP/FP/TN/FN mismatch on t3_blind:{prec}'
        assert eng_match, f'Engine exits mismatch on t3_blind:{prec}'
        assert sha_match, f'predictions_csv_sha256 mismatch on t3_blind:{prec}'
        t3_cmp[prec] = {
            'overall_cm_exact_match': True,
            'engine_exits_exact_match': True,
            'predictions_csv_sha256_exact_match': True,
            'predictions_csv_sha256': v2_c['predictions_csv_sha256'],
            'pi_v2_canonical': _extract_exit_summary(v2_c['per_exit_scorer']),
            'pi_v1_legacy': _extract_exit_summary(v1_c['per_exit_scorer']),
        }

    audit = {
        'schema': 'rpi4_group_c_methodology_audit_v1',
        'generated_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'exit_bucket_schema_fixed': EXIT_BUCKET_SCHEMA,
        'original_receipt_immutable': str(args.pi_bench_json.name),
        'major_01_live_rate_audit': {
            'reader_packets': reader_pkts,
            'packets_emitted': emitted_pkts,
            'queue_dropped_packets': qdrop_pkts,
            'processed_pct': round(100.0 * emitted_pkts / max(1, reader_pkts), 4),
            'queue_drop_pct': round(100.0 * qdrop_pkts / max(1, reader_pkts), 4),
            'peak_dequeue_rate_1s': legacy_peak_dequeue,
            'processed_pkt_ts_peak_1s': int(top5[0]['packets']),
            'processed_pkt_ts_top5_seconds': top5,
            'emitted_wall_top5_seconds': top5_wall,
            'true_arrival_peak_1s_including_drops': 'NOT_MEASURED',
            'code_fix': 'rpi4_live_capture_eval.py now records reader_arrival_rates pre-queue (including dropped packets), processed_pkt_ts_rates, and renamed dequeue_rates.',
        },
        'major_01_v2_prequeue_rerun': {
            'status': 'MEASURED_PREQUEUE_ON_PI4',
            'started_at_utc': live_v2['started_at_utc'],
            'elapsed_seconds': float(live_v2['elapsed_seconds']),
            'reader_packets': int(live_v2['reader_packets']),
            'packets_emitted': int(live_v2['packets_emitted']),
            'queue_dropped_packets': int(live_v2['queue_dropped_packets']),
            'queue_drop_pct': float(live_v2['queue_drop_pct']),
            'kernel_dropped_packets': int(live_v2['tcpdump_stats']['packets_dropped_by_kernel']),
            'reader_arrival_pkt_ts_peak_1s': int(live_v2['reader_arrival_rates']['pkt_ts_peak_1s']),
            'reader_arrival_wall_peak_1s': int(live_v2['reader_arrival_rates']['wall_peak_1s']),
            'processed_pkt_ts_peak_1s': int(live_v2['processed_pkt_ts_rates']['peak_1s_pkt_s']),
            'peak_dequeue_rate_1s': int(live_v2['dequeue_rates']['peak_dequeue_rate_1s']),
            'wall_clock_p50_s': float(live_v2['real_wall_clock_latency_s']['all_packets']['p50_s']),
            'wall_clock_p95_s': float(live_v2['real_wall_clock_latency_s']['all_packets']['p95_s']),
            'wall_clock_max_s': float(live_v2['real_wall_clock_latency_s']['all_packets']['max_s']),
            'clock_offset_pi_minus_pc_s': float(live_v2_aud['clock_offset_pi_minus_pc_s']),
            'quiet_adapted_alert_rate_aligned': float(live_v2_aud['phases']['quiet_adapted']['alert_rate']),
        },
        'major_02_exit_bucket_audit': {
            'live_predictions_rows_checked': n_rows,
            'live_predictions_scorer_diff': {
                'by_scorer': dict(sorted(shifted_by_scorer.items())),
                'total_shifted': int(sum(shifted_by_scorer.values())),
            },
            't4_blind_8h_comparison': t4_cmp,
            't3_blind_comparison': t3_cmp,
            't3_blind_status': 'VERIFIED_CANONICAL_ON_PI4',
            't3_blind_note': (
                'Re-ran t3_blind (fp32 + int8_ptq_mixed) on admin@Ras4 with --keep-csv and unified exit_bucket_utils.py '
                '(RPI4_V853_T3_CANONICAL_V2.json). Overall TP/FP/TN/FN, engine_exits, and predictions_csv_sha256 match v1 '
                'bit-for-bit; Exit-2 FPR corrects from 100.000% (TN=0) to 63.717% (TN=574) for FP32 and 90.095% (TN=104) for Q8_0.'
            ),
            'code_fix': 'Both eval_rpi4_v853_benchmark.py and eval_v853_unified_suite.py now import canonical_exit_bucket from exit_bucket_utils.py.',
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(
        f'[AUDIT GROUP-C OK] out={args.out} | '
        f'qdrop={qdrop_pkts:,}/{reader_pkts:,} ({audit["major_01_live_rate_audit"]["queue_drop_pct"]:.2f}%) | '
        f'peak_dequeue={legacy_peak_dequeue:,} | pkt_ts_peak={top5[0]["packets"]:,} | '
        f'live_shifted={audit["major_02_exit_bucket_audit"]["live_predictions_scorer_diff"]["total_shifted"]}'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
