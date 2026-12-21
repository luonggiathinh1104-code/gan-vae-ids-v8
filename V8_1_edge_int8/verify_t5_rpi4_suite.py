# -*- coding: utf-8 -*-
"""End-to-end verification script for the T5 Raspberry Pi 4 Benchmark Suite.

Builds a deterministic SLL2 (datalink=276) multi-attack locked dataset via
T2_mqtt_testbed/label_and_lock.py and validates:
  1. t5_rpi4_ablation.py    (all 5 configs x 2 interleaved repeats + slice test + T6 AUCs)
  2. t5_detection_latency.py (all 3 window/flush profiles + p50<=p95<=p99 + Hình chart)
  3. t5_profile_breakdown.py (cProfile 6-bucket attribution sum==100% + Hình 4)
  4. t5_throughput_stress.py (paced queue stress curve + Hình 3)
  5. Honest power_measurement={"status": "NOT_MEASURED"} across power-bearing reports.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import dpkt

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'

sys.path.insert(0, str(EDGE_ROOT))
sys.path.insert(0, str(T2_ROOT))
from verify_t2_toolkit import make_eth_tcp_pkt, make_eth_udp_pkt, make_sll2_from_eth


def build_synthetic_locked(out_root: Path) -> tuple:
    pcaps_dir = out_root / 'pcaps'
    pcaps_dir.mkdir(parents=True, exist_ok=True)
    benign_pcap = pcaps_dir / 'benign_01.pcap'
    atk_pcap = pcaps_dir / 'attack_mix.pcap'

    with benign_pcap.open('wb') as f:
        w = dpkt.pcap.Writer(f, linktype=276)
        for i in range(60):
            pkt = make_sll2_from_eth(make_eth_tcp_pkt(f'127.0.0.{11 + (i % 4)}', '127.0.0.1', 43000 + (i % 4), 1883, b'\xc0\x00'))
            w.writepkt(pkt, ts=1797500000.0 + i * 0.2)

    events = []
    with atk_pcap.open('wb') as f:
        w = dpkt.pcap.Writer(f, linktype=276)
        t = 1797500100.0
        for aid, (atype, is_udp) in enumerate([
            ('publish_flood', False),
            ('connect_flood', False),
            ('tcp_syn_flood', False),
            ('udp_flood_portscan', True),
        ], 1):
            s_t = t
            for j in range(15):
                if is_udp:
                    buf = make_sll2_from_eth(make_eth_udp_pkt('192.168.1.2', '192.168.1.80', 55000, 53 + j, b'U' * 32))
                elif atype == 'tcp_syn_flood':
                    buf = make_sll2_from_eth(make_eth_tcp_pkt('192.168.1.2', '192.168.1.80', 51000 + j, 1883, b''))
                else:
                    buf = make_sll2_from_eth(make_eth_tcp_pkt('192.168.1.2', '192.168.1.80', 52000 + aid, 1883, b'\x30\x05\x00\x01aOK'))
                w.writepkt(buf, ts=t)
                t += 0.08
            e_t = t
            events.append({
                'attack_id': aid,
                'attack_type': atype,
                'attacker_ip': '192.168.1.2',
                'target_ip': '192.168.1.80',
                'target_port': 1883,
                'start_epoch': s_t,
                'end_epoch': e_t,
                'packets_sent': 15,
                'tool_used': 't5_verify',
            })
            # Interleaved benign inside attack capture
            for b in range(5):
                w.writepkt(make_sll2_from_eth(make_eth_tcp_pkt('127.0.0.11', '127.0.0.1', 43010, 1883, b'\xc0\x00')), ts=t + 0.5 + b * 0.2)
            t += 3.5

    atk_log = pcaps_dir / 'attack_log.csv'
    with atk_log.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(events[0].keys()))
        w.writeheader()
        w.writerows(events)

    lock_dir = out_root / 'locked'
    subprocess.check_call([
        sys.executable, str(T2_ROOT / 'label_and_lock.py'),
        '--benign-pcaps', str(benign_pcap),
        '--attack-pcap', str(atk_pcap),
        '--attack-log', str(atk_log),
        '--out-dir', str(lock_dir),
    ], stdout=subprocess.DEVNULL)
    return lock_dir, atk_pcap


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 'verify_t5_rpi4_suite')
    p.add_argument('--keep-out', action='store_true')
    args = p.parse_args()

    out_root = args.out.resolve()
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        lock_dir, atk_pcap = build_synthetic_locked(out_root)

        # 1. T5.1 Ablation (5 configs x 2 interleaved repeats)
        abl_out = out_root / 'ablation'
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 't5_rpi4_ablation.py'),
            '--lock-dir', str(lock_dir),
            '--out', str(abl_out),
            '--repeats', '2',
            '--skip-warmup',
        ])
        abl_rep = json.loads((abl_out / 'T5_ABLATION_REPORT.json').read_text(encoding='utf-8'))
        assert abl_rep['power_measurement']['status'] == 'NOT_MEASURED'
        assert (abl_out / 'T5_ABLATION_REPORT.md').is_file()
        assert len(abl_rep['summary_by_config']) == 5
        for cname, csum in abl_rep['summary_by_config'].items():
            assert csum['repeat_prediction_parity'] is True, f'Parity failed for {cname}'
            rep = csum['representative']
            assert rep['tp'] + rep['fp'] + rep['tn'] + rep['fn'] == abl_rep['total_packets']
            assert 0.0 <= rep['pr_auc'] <= 1.0 and 0.0 <= rep['roc_auc'] <= 1.0

        # Also quick check --slice-packets extraction works cleanly
        abl_slice_out = out_root / 'ablation_slice'
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 't5_rpi4_ablation.py'),
            '--lock-dir', str(lock_dir),
            '--out', str(abl_slice_out),
            '--repeats', '1',
            '--skip-warmup',
            '--slice-packets', '60',
            '--configs', 't3_conformal_q8_0',
        ])
        assert (abl_slice_out / 'T5_ABLATION_REPORT.json').is_file()

        # 2. T5.2 Detection Latency
        lat_out = out_root / 'latency'
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 't5_detection_latency.py'),
            '--lock-dir', str(lock_dir),
            '--out', str(lat_out),
        ])
        lat_rep = json.loads((lat_out / 'T5_LATENCY_REPORT.json').read_text(encoding='utf-8'))
        assert (lat_out / 'T5_LATENCY_REPORT.md').is_file()
        assert (lat_out / 'T5_LATENCY_BY_ATTACK.png').is_file() and (lat_out / 'T5_LATENCY_BY_ATTACK.pdf').is_file()
        for pk, pres in lat_rep['profiles'].items():
            assert pres['tp'] + pres['fp'] + pres['tn'] + pres['fn'] == lat_rep['total_packets']
            ol = pres['overall_tp_latency']
            if ol['count'] > 0:
                assert ol['p50_ms'] <= ol['p95_ms'] <= ol['p99_ms'] <= ol['max_ms']

        # 3. T5.3 cProfile Breakdown
        prof_out = out_root / 'profile'
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 't5_profile_breakdown.py'),
            '--pcap', str(atk_pcap),
            '--out', str(prof_out),
            '--limit-per-file', '80',
        ])
        prof_rep = json.loads((prof_out / 'T5_PROFILE_BREAKDOWN.json').read_text(encoding='utf-8'))
        assert (prof_out / 'raw_profile.prof').is_file() and (prof_out / 'T5_PROFILE_BREAKDOWN.md').is_file()
        assert (prof_out / 'T5_PROFILE_BREAKDOWN.png').is_file() and (prof_out / 'T5_PROFILE_BREAKDOWN.pdf').is_file()
        pct_sum = sum(prof_rep['buckets_pct'].values())
        assert 99.9 <= pct_sum <= 100.1, f'Bucket percentages did not sum to 100%: {pct_sum}'

        # 4. T5.4 Throughput Stress (paced mode)
        stress_out = out_root / 'stress'
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 't5_throughput_stress.py'),
            '--pcap', str(atk_pcap),
            '--out', str(stress_out),
            '--mode', 'paced',
            '--rates', '200', '600', '1500',
            '--duration', '1.2',
            '--queue-size', '64',
        ])
        stress_rep = json.loads((stress_out / 'T5_THROUGHPUT_STRESS.json').read_text(encoding='utf-8'))
        assert stress_rep['power_measurement']['status'] == 'NOT_MEASURED'
        assert (stress_out / 'T5_THROUGHPUT_STRESS.md').is_file()
        assert (stress_out / 'T5_THROUGHPUT_CURVE.png').is_file() and (stress_out / 'T5_THROUGHPUT_CURVE.pdf').is_file()
        assert len(stress_rep['steps']) == 3
        for st in stress_rep['steps']:
            assert st['offered_packets'] > 0 and st['processed_packets'] > 0

        print(
            f"[PASS] T5 Raspberry Pi 4 Suite verified: ablation (5 configs, parity=True), "
            f"latency (3 profiles), cProfile (sum={pct_sum:.2f}%), throughput stress (3 rates), "
            f"and honest power_measurement=NOT_MEASURED!"
        )
        return 0
    finally:
        if not args.keep_out:
            shutil.rmtree(out_root, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
