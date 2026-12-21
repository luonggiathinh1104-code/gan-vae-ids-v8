# -*- coding: utf-8 -*-
"""Verify V8.1 Edge PCAP reader produces 100% identical predictions on LINKTYPE_LINUX_SLL2 (276) vs Ethernet (1)."""
import argparse
import csv
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import dpkt

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent


def _eth_tcp(src_ip: str, dst_ip: str, sport: int, dport: int, payload: bytes) -> bytes:
    tcp = dpkt.tcp.TCP(sport=sport, dport=dport, seq=100, ack=1, flags=dpkt.tcp.TH_PUSH | dpkt.tcp.TH_ACK, data=payload)
    ip = dpkt.ip.IP(src=socket.inet_aton(src_ip), dst=socket.inet_aton(dst_ip), p=dpkt.ip.IP_PROTO_TCP, data=tcp)
    ip.len = len(ip)
    eth = dpkt.ethernet.Ethernet(src=b'\x00\x11\x22\x33\x44\x55', dst=b'\x66\x77\x88\x99\xaa\xbb', type=dpkt.ethernet.ETH_TYPE_IP, data=ip)
    return bytes(eth)


def _eth_udp(src_ip: str, dst_ip: str, sport: int, dport: int, payload: bytes) -> bytes:
    udp = dpkt.udp.UDP(sport=sport, dport=dport, data=payload)
    ip = dpkt.ip.IP(src=socket.inet_aton(src_ip), dst=socket.inet_aton(dst_ip), p=dpkt.ip.IP_PROTO_UDP, data=udp)
    ip.len = len(ip)
    eth = dpkt.ethernet.Ethernet(src=b'\x00\x11\x22\x33\x44\x55', dst=b'\x66\x77\x88\x99\xaa\xbb', type=dpkt.ethernet.ETH_TYPE_IP, data=ip)
    return bytes(eth)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--precision', default='int8_ptq_mixed')
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 'verify_sll2_compat')
    args = p.parse_args()

    out_root = args.out.resolve()
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    frames = []
    ts = 1797430000.0
    for i in range(45):
        payload = b'\x30\x0c\x00\x04test' + f'{i:06d}'.encode('ascii')
        frames.append((ts, _eth_tcp('192.168.1.50', '192.168.1.80', 41000 + (i % 5), 1883, payload)))
        ts += 0.2
    for i in range(15):
        frames.append((ts, _eth_udp('192.168.1.253', '192.168.1.80', 55000, 53 + i, b'SCAN' * 8)))
        ts += 0.1

    eth_pcap = out_root / 'eth_link1.pcap'
    sll2_pcap = out_root / 'sll2_link276.pcap'
    with eth_pcap.open('wb') as f:
        w = dpkt.pcap.Writer(f, linktype=1)
        for t, buf in frames:
            w.writepkt(buf, ts=t)
    with sll2_pcap.open('wb') as f:
        w = dpkt.pcap.Writer(f, linktype=276)
        for t, buf in frames:
            sll2_buf = buf[12:14] + (b'\x00' * 18) + buf[14:]
            w.writepkt(sll2_buf, ts=t)

    eth_out = out_root / 'run_eth'
    sll2_out = out_root / 'run_sll2'
    for pcap_path, run_out in [(eth_pcap, eth_out), (sll2_pcap, sll2_out)]:
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
            '--precision', args.precision, '--ort-threads', '1',
            '--pcap', str(pcap_path), '--out', str(run_out),
        ], cwd=str(DATN))

    with (eth_out / 'predictions.csv').open('r', encoding='utf-8') as fe, \
         (sll2_out / 'predictions.csv').open('r', encoding='utf-8') as fs:
        rows_e = list(csv.DictReader(fe))
        rows_s = list(csv.DictReader(fs))

    if len(rows_e) != len(frames) or rows_e != rows_s:
        print(f'[FAIL] SLL2 parity mismatch: eth_rows={len(rows_e)} sll2_rows={len(rows_s)}', file=sys.stderr)
        return 1

    print(f'[PASS] SLL2 (datalink=276) vs Ethernet (datalink=1) verified: {len(rows_e)}/{len(frames)} rows identical ({args.precision})!')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
