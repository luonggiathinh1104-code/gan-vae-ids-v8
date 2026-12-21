# -*- coding: utf-8 -*-
"""End-to-end verification script for evaluate_t2_locked.py (SLL2 276, exact scoring & tamper lock check)."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import dpkt

T2_ROOT = Path(__file__).resolve().parent
DATN_ROOT = T2_ROOT.parent
EDGE_ROOT = DATN_ROOT / 'V8_1_edge_int8'

sys.path.insert(0, str(T2_ROOT))
from verify_t2_toolkit import make_eth_tcp_pkt, make_eth_udp_pkt, make_sll2_from_eth


def _assert_recomputed_cm(cm: dict) -> None:
    tp, fp, tn, fn = cm['tp'], cm['fp'], cm['tn'], cm['fn']
    assert cm['total_packets'] == tp + fp + tn + fn
    if tp + fp > 0:
        assert abs(cm['precision'] - round(tp / (tp + fp), 6)) < 1e-9
    if tp + fn > 0:
        assert abs(cm['recall'] - round(tp / (tp + fn), 6)) < 1e-9
    if 2 * tp + fp + fn > 0:
        assert abs(cm['f1'] - round(2 * tp / (2 * tp + fp + fn), 6)) < 1e-9
    if fp + tn > 0:
        assert abs(cm['fpr'] - round(fp / (fp + tn), 6)) < 1e-9


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=T2_ROOT / '_verify_eval_out')
    p.add_argument('--keep-out', action='store_true')
    args = p.parse_args()

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        benign_pcap = out / 'benign_01.pcap'
        atk_pcap = out / 'attack_mix.pcap'
        with benign_pcap.open('wb') as f:
            w = dpkt.pcap.Writer(f, linktype=276)
            for i in range(30):
                pkt = make_sll2_from_eth(make_eth_tcp_pkt('127.0.0.1', '127.0.0.1', 43000 + (i % 4), 1883, b'\xc0\x00'))
                w.writepkt(pkt, ts=1797400000.0 + i * 0.5)

        events = []
        with atk_pcap.open('wb') as f:
            w = dpkt.pcap.Writer(f, linktype=276)
            t = 1797401000.0
            s1 = t
            for j in range(15):
                pkt = make_sll2_from_eth(make_eth_tcp_pkt('192.168.1.253', '192.168.1.80', 51000, 1883, b'\x30\x05\x00\x01aOK'))
                w.writepkt(pkt, ts=t)
                t += 0.05
            e1 = t
            events.append({'attack_id': 1, 'attack_type': 'publish_flood', 'attacker_ip': '192.168.1.253', 'target_ip': '192.168.1.80', 'target_port': 1883, 'start_epoch': s1, 'end_epoch': e1, 'packets_sent': 15, 'tool_used': 'verify'})
            # Interleaved benign inside attack capture
            for j in range(5):
                pkt = make_sll2_from_eth(make_eth_tcp_pkt('127.0.0.1', '127.0.0.1', 43010, 1883, b'\xc0\x00'))
                w.writepkt(pkt, ts=t + 0.2 + j * 0.1)
            t += 2.0
            s2 = t
            for j in range(10):
                pkt = make_sll2_from_eth(make_eth_udp_pkt('192.168.1.253', '192.168.1.80', 56000, 53 + j, b'SCAN' * 8))
                w.writepkt(pkt, ts=t)
                t += 0.05
            e2 = t
            events.append({'attack_id': 2, 'attack_type': 'udp_flood_portscan', 'attacker_ip': '192.168.1.253', 'target_ip': '192.168.1.80', 'target_port': 1883, 'start_epoch': s2, 'end_epoch': e2, 'packets_sent': 10, 'tool_used': 'verify'})

        atk_log = out / 'attack_log.csv'
        with atk_log.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(events[0].keys()))
            w.writeheader()
            w.writerows(events)

        lock_dir = out / 'locked'
        subprocess.check_call([
            sys.executable, str(T2_ROOT / 'label_and_lock.py'),
            '--benign-pcaps', str(benign_pcap),
            '--attack-pcap', str(atk_pcap),
            '--attack-log', str(atk_log),
            '--out-dir', str(lock_dir),
        ])

        eval_dir = out / 'eval_out'
        subprocess.check_call([
            sys.executable, str(T2_ROOT / 'evaluate_t2_locked.py'),
            '--lock-dir', str(lock_dir),
            '--edge-root', str(EDGE_ROOT),
            '--out-dir', str(eval_dir),
            '--attack-log', str(atk_log),
            '--precisions', 'int8_ptq_mixed', 'fp32',
            '--ort-threads', '1',
        ])

        report = json.loads((eval_dir / 'T2_EVALUATION_REPORT.json').read_text(encoding='utf-8'))
        assert report['lock_verified'] is True
        assert report['total_packets'] == 60
        assert (eval_dir / 'T2_EVALUATION_REPORT.md').is_file()
        assert len(report['runs']) == 2
        for r in report['runs']:
            _assert_recomputed_cm(r['overall'])
            assert r['overall']['total_packets'] == 60
            assert r['benign_phase']['total_packets'] == 30
            assert r['attack_mix_phase']['total_packets'] == 30
            assert r['per_attack_type']['publish_flood']['total_packets'] == 15
            assert r['per_attack_type']['udp_flood_portscan']['total_packets'] == 10

        # Tamper test: flip 1 byte in packet_labels.u8 -> evaluate_t2_locked.py must fail!
        u8_path = lock_dir / 'packet_labels.u8'
        raw_u8 = bytearray(u8_path.read_bytes())
        raw_u8[0] = 1 - raw_u8[0]
        u8_path.write_bytes(bytes(raw_u8))

        tamper = subprocess.run([
            sys.executable, str(T2_ROOT / 'evaluate_t2_locked.py'),
            '--lock-dir', str(lock_dir),
            '--edge-root', str(EDGE_ROOT),
            '--out-dir', str(out / 'eval_tampered'),
            '--attack-log', str(atk_log),
            '--precisions', 'int8_ptq_mixed',
        ], capture_output=True, text=True)
        assert tamper.returncode != 0, 'Tampered packet_labels.u8 MUST be rejected!'
        assert 'LOCK FAIL' in (tamper.stderr + tamper.stdout)

        print('[PASS] evaluate_t2_locked.py verified: LOCK SHA-256 enforcement, SLL2 (276) int8_ptq_mixed & fp32 scoring, exact CM arithmetic, and tamper rejection!')
        return 0
    finally:
        if not args.keep_out and out.exists():
            shutil.rmtree(out, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
