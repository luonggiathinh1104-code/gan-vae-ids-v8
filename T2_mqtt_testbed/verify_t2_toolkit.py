# -*- coding: utf-8 -*-
"""Automated dry-run & synthetic-PCAP flow-labeling verification for T2_mqtt_testbed/."""
import csv
import hashlib
import json
import shutil
import socket
import struct
import subprocess
import sys
from pathlib import Path

import dpkt

T2_ROOT = Path(__file__).resolve().parent


def make_eth_tcp_pkt(src_ip: str, dst_ip: str, sport: int, dport: int, payload: bytes) -> bytes:
    tcp = dpkt.tcp.TCP(sport=sport, dport=dport, seq=100, ack=1, flags=dpkt.tcp.TH_PUSH | dpkt.tcp.TH_ACK, data=payload)
    ip = dpkt.ip.IP(src=socket.inet_aton(src_ip), dst=socket.inet_aton(dst_ip), p=dpkt.ip.IP_PROTO_TCP, data=tcp)
    ip.len = len(ip)
    eth = dpkt.ethernet.Ethernet(src=b'\x00\x11\x22\x33\x44\x55', dst=b'\x66\x77\x88\x99\xaa\xbb', type=dpkt.ethernet.ETH_TYPE_IP, data=ip)
    return bytes(eth)


def make_eth_udp_pkt(src_ip: str, dst_ip: str, sport: int, dport: int, payload: bytes) -> bytes:
    udp = dpkt.udp.UDP(sport=sport, dport=dport, data=payload)
    ip = dpkt.ip.IP(src=socket.inet_aton(src_ip), dst=socket.inet_aton(dst_ip), p=dpkt.ip.IP_PROTO_UDP, data=udp)
    ip.len = len(ip)
    eth = dpkt.ethernet.Ethernet(src=b'\x00\x11\x22\x33\x44\x55', dst=b'\x66\x77\x88\x99\xaa\xbb', type=dpkt.ethernet.ETH_TYPE_IP, data=ip)
    return bytes(eth)


def make_sll2_from_eth(eth_bytes: bytes) -> bytes:
    # Convert 14-byte Ethernet frame to 20-byte LINKTYPE_LINUX_SLL2 (276) frame
    return eth_bytes[12:14] + (b'\x00' * 18) + eth_bytes[14:]


def main():
    capture_sh = (T2_ROOT / 'capture_benign_14h.sh').read_text(encoding='utf-8')
    assert '-G 3600' in capture_sh and '-Z root' in capture_sh, (
        'capture_benign_14h.sh must pass -Z root with -G rotation to avoid tcpdump permission errors on file rotation'
    )
    pys = [str(T2_ROOT / n) for n in ['sensor_simulator.py', 'attack_runner.py', 'label_and_lock.py', 'verify_t2_toolkit.py']]
    subprocess.check_call([sys.executable, '-m', 'py_compile', *pys])
    subprocess.check_call([sys.executable, str(T2_ROOT / 'sensor_simulator.py'), '--help'], stdout=subprocess.DEVNULL)
    subprocess.check_call([sys.executable, str(T2_ROOT / 'attack_runner.py'), '--help'], stdout=subprocess.DEVNULL)
    subprocess.check_call([sys.executable, str(T2_ROOT / 'label_and_lock.py'), '--help'], stdout=subprocess.DEVNULL)

    tmp = T2_ROOT / '_verify_tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        # 1. Verify dry-run attack_runner log generation
        subprocess.check_call([
            sys.executable, str(T2_ROOT / 'attack_runner.py'),
            '--dry-run', '--duration', '5', '--gap-seconds', '1',
            '--out-dir', str(tmp / 'dry_atk'),
        ], stdout=subprocess.DEVNULL)
        assert (tmp / 'dry_atk' / 'attack_log.csv').is_file()

        # 2. Build synthetic benign + 6-attack PCAP + matching attack_log.csv and test label_and_lock
        benign_pcap = tmp / 'benign.pcap'
        atk_pcap = tmp / 'attack.pcap'
        with benign_pcap.open('wb') as f:
            w = dpkt.pcap.Writer(f)
            for i in range(40):
                w.writepkt(make_eth_tcp_pkt(f'10.0.0.{10 + (i % 10)}', '10.0.0.2', 40000 + i, 1883, b'\xc0\x00'), ts=1000.0 + i)

        atk_types = [
            'publish_flood', 'connect_flood', 'mqtt_bruteforce',
            'mqtt_malformed_fuzz', 'tcp_syn_flood', 'udp_flood_portscan',
        ]
        atk_events = []
        with atk_pcap.open('wb') as f:
            w = dpkt.pcap.Writer(f)
            ts = 2000.0
            for idx, atype in enumerate(atk_types, 1):
                s_ts = ts
                for j in range(10):
                    if atype == 'udp_flood_portscan':
                        pkt = make_eth_udp_pkt('10.0.0.99', '10.0.0.2', 55000 + idx, 53 + j, b'U' * 64)
                    else:
                        pkt = make_eth_tcp_pkt('10.0.0.99', '10.0.0.2', 50000 + idx * 20 + j, 1883, b'\x30\x05\x00\x01aOK')
                    w.writepkt(pkt, ts=ts)
                    ts += 0.1
                # Interleave benign sensor traffic inside attack capture (different IP -> must remain label=0)
                w.writepkt(make_eth_tcp_pkt('10.0.0.15', '10.0.0.2', 41000 + idx, 1883, b'\xc0\x00'), ts=ts + 0.05)
                e_ts = ts
                atk_events.append({
                    'attack_id': idx,
                    'attack_type': atype,
                    'attacker_ip': '10.0.0.99',
                    'target_ip': '10.0.0.2',
                    'target_port': 1883,
                    'start_epoch': s_ts,
                    'end_epoch': e_ts,
                    'packets_sent': 10,
                    'tool_used': 'synthetic_verify',
                })
                ts += 2.0

        atk_log = tmp / 'attack_log.csv'
        with atk_log.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(atk_events[0].keys()))
            w.writeheader()
            w.writerows(atk_events)

        locked_dir = tmp / 'locked'
        subprocess.check_call([
            sys.executable, str(T2_ROOT / 'label_and_lock.py'),
            '--benign-pcaps', str(benign_pcap),
            '--attack-pcap', str(atk_pcap),
            '--attack-log', str(atk_log),
            '--out-dir', str(locked_dir),
        ])

        lock = json.loads((locked_dir / 'LOCK.json').read_text(encoding='utf-8'))
        assert lock['total_packets'] == 40 + 6 * 11
        assert lock['locked_before_first_model_run'] is True
        assert all(lock['attack_packets_by_type'][t] == 10 for t in atk_types)
        flow_rows = list(csv.DictReader((locked_dir / 'flow_labels.csv').open('r', encoding='utf-8')))
        for row in flow_rows:
            is_atk_ip = ('10.0.0.99' in row['src_ip'] or '10.0.0.99' in row['dst_ip'])
            assert int(row['label']) == (1 if is_atk_ip else 0), f'Wrong flow label: {row}'
        audit_rows = list(csv.DictReader((locked_dir / 'sample_50_flows_audit.csv').open('r', encoding='utf-8')))
        assert len(audit_rows) == min(50, len(flow_rows))
        expected_u8_sha = hashlib.sha256((locked_dir / 'packet_labels.u8').read_bytes()).hexdigest()
        assert lock['artifacts']['packet_labels.u8'] == expected_u8_sha

        # 3. Verify LINKTYPE_LINUX_SLL2 (datalink=276, tcpdump -i any on modern Linux/RPi4),
        # flow-consistent trailing packet labeling, and target_ip scoping (mDNS excluded).
        sll2_benign = tmp / 'sll2_benign.pcap'
        sll2_atk = tmp / 'sll2_atk.pcap'
        with sll2_benign.open('wb') as f:
            w = dpkt.pcap.Writer(f, linktype=276)
            for i in range(12):
                w.writepkt(make_sll2_from_eth(make_eth_tcp_pkt(f'10.0.0.{10 + (i % 4)}', '10.0.0.2', 42000 + i, 1883, b'\xc0\x00')), ts=1000.0 + i)
        with sll2_atk.open('wb') as f:
            w = dpkt.pcap.Writer(f, linktype=276)
            for j in range(5):
                w.writepkt(make_sll2_from_eth(make_eth_tcp_pkt('10.0.0.99', '10.0.0.2', 52000 + j, 1883, b'\x30\x05\x00\x01aOK')), ts=2000.0 + j * 0.1)
            # Unrelated mDNS broadcast from attacker IP inside attack window -> must remain benign (0)
            w.writepkt(make_sll2_from_eth(make_eth_udp_pkt('10.0.0.99', '224.0.0.251', 5353, 5353, b'MDNS' * 4)), ts=2000.25)
            for j in range(3):
                w.writepkt(make_sll2_from_eth(make_eth_udp_pkt('10.0.0.99', '10.0.0.2', 56000, 53 + j, b'U' * 32)), ts=2002.0 + j * 0.1)
            # Trailing packet of existing publish_flood flow well past end_epoch + tol -> must remain publish_flood (1)
            w.writepkt(make_sll2_from_eth(make_eth_tcp_pkt('10.0.0.99', '10.0.0.2', 52000, 1883, b'\xe0\x00')), ts=2006.0)
            # Ephemeral port reuse: tcp_syn_flood later reuses sport=52000 -> active & trailing packets must be tcp_syn_flood
            for j in range(2):
                w.writepkt(make_sll2_from_eth(make_eth_tcp_pkt('10.0.0.99', '10.0.0.2', 52000, 1883, b'')), ts=2010.0 + j * 0.1)
            w.writepkt(make_sll2_from_eth(make_eth_tcp_pkt('10.0.0.99', '10.0.0.2', 52000, 1883, b'')), ts=2015.0)
        sll2_log = tmp / 'sll2_attack_log.csv'
        with sll2_log.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['attack_id', 'attack_type', 'attacker_ip', 'target_ip', 'target_port', 'start_epoch', 'end_epoch', 'packets_sent', 'tool_used'])
            w.writeheader()
            w.writerow({'attack_id': 1, 'attack_type': 'publish_flood', 'attacker_ip': '10.0.0.99', 'target_ip': '10.0.0.2', 'target_port': 1883, 'start_epoch': 2000.0, 'end_epoch': 2001.0, 'packets_sent': 5, 'tool_used': 'sll2_test'})
            w.writerow({'attack_id': 2, 'attack_type': 'udp_flood_portscan', 'attacker_ip': '10.0.0.99', 'target_ip': '10.0.0.2', 'target_port': 1883, 'start_epoch': 2002.0, 'end_epoch': 2003.0, 'packets_sent': 3, 'tool_used': 'sll2_test'})
            w.writerow({'attack_id': 3, 'attack_type': 'tcp_syn_flood', 'attacker_ip': '10.0.0.99', 'target_ip': '10.0.0.2', 'target_port': 1883, 'start_epoch': 2010.0, 'end_epoch': 2011.0, 'packets_sent': 2, 'tool_used': 'sll2_test'})
        sll2_locked = tmp / 'locked_sll2'
        subprocess.check_call([
            sys.executable, str(T2_ROOT / 'label_and_lock.py'),
            '--benign-pcaps', str(sll2_benign),
            '--attack-pcap', str(sll2_atk),
            '--attack-log', str(sll2_log),
            '--out-dir', str(sll2_locked),
        ])
        sll2_manifest = json.loads((sll2_locked / 'LOCK.json').read_text(encoding='utf-8'))
        assert sll2_manifest['total_packets'] == 25
        assert sll2_manifest['total_flows'] == 21
        assert sll2_manifest['attack_packets_by_type'] == {'publish_flood': 6, 'tcp_syn_flood': 3, 'udp_flood_portscan': 3}
        assert sll2_manifest['flows_by_type'] == {'benign': 13, 'publish_flood': 4, 'tcp_syn_flood': 1, 'udp_flood_portscan': 3}
        u8_bytes = (sll2_locked / 'packet_labels.u8').read_bytes()
        assert u8_bytes.count(0) == 13 and u8_bytes.count(1) == 12
        # Unrelated mDNS broadcast (global index 12+5=17) must be 0
        assert u8_bytes[17] == 0
        tid_bytes = (sll2_locked / 'packet_type_ids.u8').read_bytes()
        type_table = sll2_manifest['attack_type_table']
        assert tid_bytes[17] == 0
        # index 21 (ts=2006.0) -> trailing publish_flood; indices 22,23,24 -> active & trailing tcp_syn_flood
        assert type_table[tid_bytes[21] - 1] == 'publish_flood'
        assert all(type_table[tid_bytes[idx] - 1] == 'tcp_syn_flood' for idx in (22, 23, 24))
        sll2_flows = list(csv.DictReader((sll2_locked / 'flow_labels.csv').open('r', encoding='utf-8')))
        assert sum(int(r['packets']) for r in sll2_flows if int(r['label']) == 1) == u8_bytes.count(1)
        assert sll2_manifest['artifacts']['packet_labels.u8'] == hashlib.sha256(u8_bytes).hexdigest()
        assert sll2_manifest['artifacts']['packet_type_ids.u8'] == hashlib.sha256(tid_bytes).hexdigest()

        print('[PASS] T2 toolkit syntax, dry-run, 6-attack flow labeling (100% accurate), SLL2 (276), 50-flow sample & LOCK.json verified!')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
