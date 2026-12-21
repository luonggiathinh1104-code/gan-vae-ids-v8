# -*- coding: utf-8 -*-
"""T2 Ground-Truth Flow Labeler & Pre-Evaluation SHA-256 Locker (LOCK.json).

Reads benign + attack PCAPs and `attack_log.csv`, assigns exact flow-level and
packet-level labels by `(attacker_ip, [start_epoch, end_epoch])`, exports:
  - flow_labels.csv
  - packet_labels.u8
  - sample_50_flows_audit.csv  (for 50-flow manual 100% correctness audit)
  - LOCK.json                  (SHA-256 manifest to submit BEFORE first model run)
"""
import argparse
import csv
import datetime
import hashlib
import json
import random
import socket
import struct
from collections import Counter, OrderedDict
from pathlib import Path

import dpkt


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def open_pcap_any(path: Path):
    f = path.open('rb')
    magic = f.read(4)
    f.seek(0)
    if magic == b'\x0a\x0d\x0d\x0a':
        r = dpkt.pcapng.Reader(f)
    else:
        r = dpkt.pcap.Reader(f)
    return f, r.datalink(), r


def extract_tuple(buf: bytes, link: int):
    if link == 113:
        sll = dpkt.sll.SLL(buf)
        eth_buf = b'\x00' * 12 + struct.pack('!H', sll.ethtype) + buf[16:]
    elif link == 276:
        # LINKTYPE_LINUX_SLL2 (20-byte header: bytes 0:2 = big-endian EtherType, payload at 20:)
        if len(buf) < 20:
            return None
        eth_buf = b'\x00' * 12 + buf[0:2] + buf[20:]
    elif link == 1:
        eth_buf = buf
    else:
        return None
    eth = dpkt.ethernet.Ethernet(eth_buf)
    ip = eth.data
    if isinstance(ip, dpkt.ip.IP):
        src_ip = socket.inet_ntop(socket.AF_INET, ip.src)
        dst_ip = socket.inet_ntop(socket.AF_INET, ip.dst)
        proto_num = int(ip.p)
    elif isinstance(ip, dpkt.ip6.IP6):
        src_ip = socket.inet_ntop(socket.AF_INET6, ip.src)
        dst_ip = socket.inet_ntop(socket.AF_INET6, ip.dst)
        proto_num = int(getattr(ip, 'p', ip.nxt))
    else:
        return ('OTHER', '0.0.0.0', 0, '0.0.0.0', 0)

    t = getattr(ip, 'data', None)
    if isinstance(t, dpkt.tcp.TCP):
        return ('TCP', src_ip, int(t.sport), dst_ip, int(t.dport))
    if isinstance(t, dpkt.udp.UDP):
        return ('UDP', src_ip, int(t.sport), dst_ip, int(t.dport))
    if isinstance(t, dpkt.icmp.ICMP):
        return ('ICMP', src_ip, int(t.type), dst_ip, int(t.code))
    return (f'IP_{proto_num}', src_ip, 0, dst_ip, 0)


def flow_key_str(tup) -> str:
    proto, sip, sp, dip, dp = tup
    a = (sip, sp)
    b = (dip, dp)
    lo, hi = (a, b) if a <= b else (b, a)
    return f'{proto}|{lo[0]}:{lo[1]}<->{hi[0]}:{hi[1]}'


def load_attack_events(csv_path: Path) -> list:
    events = []
    if csv_path is None or not csv_path.is_file():
        return events
    with csv_path.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            events.append({
                'attack_id': row['attack_id'],
                'attack_type': row['attack_type'],
                'attacker_ip': row['attacker_ip'].strip(),
                'target_ip': (row.get('target_ip') or '').strip(),
                'start_epoch': float(row['start_epoch']),
                'end_epoch': float(row['end_epoch']),
            })
    return events


def match_attack_event_record(src_ip: str, dst_ip: str, ts: float, events: list, tol: float):
    for ev in events:
        if ev['start_epoch'] - tol <= ts <= ev['end_epoch'] + tol:
            atk_ip = ev['attacker_ip']
            tgt_ip = ev.get('target_ip', '')
            if tgt_ip:
                if (src_ip == atk_ip and dst_ip == tgt_ip) or (src_ip == tgt_ip and dst_ip == atk_ip):
                    return ev
            elif src_ip == atk_ip or dst_ip == atk_ip:
                return ev
    return None


def match_attack_event(src_ip: str, dst_ip: str, ts: float, events: list, tol: float):
    ev = match_attack_event_record(src_ip, dst_ip, ts, events, tol)
    return ev['attack_type'] if ev is not None else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benign-pcaps', nargs='*', type=Path, default=[])
    p.add_argument('--attack-pcap', nargs='*', type=Path, default=[])
    p.add_argument('--attack-log', type=Path, default=None)
    p.add_argument('--time-tolerance', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=20261215)
    p.add_argument('--out-dir', type=Path, default=Path('t2_locked_dataset'))
    args = p.parse_args()

    all_inputs = [('benign', p) for p in args.benign_pcaps] + [('attack_mix', p) for p in args.attack_pcap]
    if not all_inputs:
        raise SystemExit('Provide at least one --benign-pcaps or --attack-pcap')
    for _, path in all_inputs:
        if not path.is_file():
            raise FileNotFoundError(f'Missing PCAP: {path}')

    events = load_attack_events(args.attack_log)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: resolve attack flows across attack_mix captures so trailing packets
    # (FIN/RST/retransmits/delayed UDP) of an attack flow match flow_labels.csv,
    # while recording (event_start, attack_type) per flow for ephemeral port reuse.
    attack_flow_votes = {}
    attack_flow_events = {}
    for role, pcap_path in all_inputs:
        if role != 'attack_mix':
            continue
        f, link, reader = open_pcap_any(pcap_path)
        try:
            for ts, buf in reader:
                ts_f = float(ts)
                tup = extract_tuple(buf, link) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                _, sip, _, dip, _ = tup
                ev = match_attack_event_record(sip, dip, ts_f, events, args.time_tolerance)
                if ev is not None:
                    fkey = flow_key_str(tup)
                    votes = attack_flow_votes.get(fkey)
                    if votes is None:
                        votes = Counter()
                        attack_flow_votes[fkey] = votes
                        attack_flow_events[fkey] = set()
                    votes[ev['attack_type']] += 1
                    attack_flow_events[fkey].add((float(ev['start_epoch']), ev['attack_type']))
        finally:
            f.close()

    attack_flow_type = {
        fkey: votes.most_common(1)[0][0]
        for fkey, votes in attack_flow_votes.items()
    }
    attack_flow_event_starts = {
        fkey: sorted(ev_set, key=lambda pair: pair[0])
        for fkey, ev_set in attack_flow_events.items()
    }
    type_table = sorted(set(attack_flow_type.values()))
    if len(type_table) > 255:
        raise ValueError(f'Too many distinct attack types for uint8 table: {len(type_table)}')
    type_to_id = {name: idx + 1 for idx, name in enumerate(type_table)}

    flows = OrderedDict()
    pkt_labels = bytearray()
    pkt_type_ids = bytearray()
    input_meta = []
    attack_pkt_counts = Counter()

    # Pass 2: flow-consistent packet labeling and manifest export
    for role, pcap_path in all_inputs:
        f, link, reader = open_pcap_any(pcap_path)
        n_pkt = 0
        n_atk = 0
        try:
            for ts, buf in reader:
                ts_f = float(ts)
                tup = extract_tuple(buf, link) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                proto, sip, sp, dip, dp = tup
                fkey = flow_key_str(tup)
                matched = None
                if role == 'attack_mix':
                    ev = match_attack_event_record(sip, dip, ts_f, events, args.time_tolerance)
                    if ev is not None:
                        matched = ev['attack_type']
                    elif fkey in attack_flow_type:
                        ev_list = attack_flow_event_starts.get(fkey, ())
                        prior = [atype for ev_start, atype in ev_list if ev_start <= ts_f + args.time_tolerance]
                        matched = prior[-1] if prior else attack_flow_type[fkey]
                lbl = 1 if matched is not None else 0
                if lbl:
                    n_atk += 1
                    attack_pkt_counts[matched] += 1
                    pkt_type_ids.append(type_to_id[matched])
                else:
                    pkt_type_ids.append(0)
                pkt_labels.append(lbl)
                n_pkt += 1

                rec = flows.get(fkey)
                if rec is None:
                    rec = {
                        'flow_key': fkey,
                        'capture_role': role,
                        'proto': proto,
                        'src_ip': sip,
                        'sport': sp,
                        'dst_ip': dip,
                        'dport': dp,
                        'first_ts': ts_f,
                        'last_ts': ts_f,
                        'packets': 0,
                        'bytes': 0,
                        'label': 0,
                        '_atk_votes': Counter(),
                    }
                    flows[fkey] = rec
                rec['first_ts'] = min(rec['first_ts'], ts_f)
                rec['last_ts'] = max(rec['last_ts'], ts_f)
                rec['packets'] += 1
                rec['bytes'] += len(buf)
                if lbl:
                    rec['label'] = 1
                    rec['_atk_votes'][matched] += 1
        finally:
            f.close()
        input_meta.append({
            'file': str(pcap_path),
            'name': pcap_path.name,
            'role': role,
            'packets': n_pkt,
            'attack_packets': n_atk,
            'benign_packets': n_pkt - n_atk,
            'bytes': pcap_path.stat().st_size,
            'sha256': sha256_file(pcap_path),
        })

    flow_rows = []
    flow_atk_counts = Counter()
    for rec in flows.values():
        votes = rec.pop('_atk_votes')
        atk_type = votes.most_common(1)[0][0] if votes else 'benign'
        rec['attack_type'] = atk_type
        flow_atk_counts[atk_type] += 1
        flow_rows.append(rec)

    if sum(r['packets'] for r in flow_rows if r['label'] == 1) != pkt_labels.count(1):
        raise RuntimeError('Flow-level vs packet-level attack packet count mismatch')

    flow_csv = args.out_dir / 'flow_labels.csv'
    fieldnames = ['flow_key', 'capture_role', 'proto', 'src_ip', 'sport', 'dst_ip', 'dport',
                  'first_ts', 'last_ts', 'packets', 'bytes', 'label', 'attack_type']
    with flow_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flow_rows)

    pkt_u8 = args.out_dir / 'packet_labels.u8'
    pkt_u8.write_bytes(bytes(pkt_labels))
    pkt_tid_u8 = args.out_dir / 'packet_type_ids.u8'
    pkt_tid_u8.write_bytes(bytes(pkt_type_ids))

    # Stratified sample of 50 flows for manual verification (T2 acceptance criterion)
    rng = random.Random(args.seed)
    by_type = {}
    for row in flow_rows:
        by_type.setdefault(row['attack_type'], []).append(row)
    sample = []
    types_sorted = sorted(by_type)
    per_bucket = max(1, 50 // max(1, len(types_sorted)))
    for tname in types_sorted:
        pool = list(by_type[tname])
        rng.shuffle(pool)
        sample.extend(pool[:per_bucket])
    if len(sample) < min(50, len(flow_rows)):
        picked_keys = {r['flow_key'] for r in sample}
        rem = [r for r in flow_rows if r['flow_key'] not in picked_keys]
        rng.shuffle(rem)
        sample.extend(rem[:max(0, 50 - len(sample))])
    sample = sample[:50]
    audit_csv = args.out_dir / 'sample_50_flows_audit.csv'
    with audit_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sample)

    lock_doc = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'locked_before_first_model_run': True,
        'policy': 'Submit LOCK.json SHA-256 digests to advisor/NCS before running any IDS model. Do not modify code/thresholds from this test set.',
        'total_packets': len(pkt_labels),
        'total_flows': len(flow_rows),
        'attack_packets_by_type': dict(sorted(attack_pkt_counts.items())),
        'attack_type_table': type_table,
        'flows_by_type': dict(sorted(flow_atk_counts.items())),
        'inputs_pcaps': input_meta,
        'artifacts': {
            'attack_log.csv': sha256_file(args.attack_log) if args.attack_log and args.attack_log.is_file() else None,
            'flow_labels.csv': sha256_file(flow_csv),
            'packet_labels.u8': sha256_file(pkt_u8),
            'packet_type_ids.u8': sha256_file(pkt_tid_u8),
            'sample_50_flows_audit.csv': sha256_file(audit_csv),
        },
    }
    lock_path = args.out_dir / 'LOCK.json'
    lock_path.write_text(json.dumps(lock_doc, indent=2), encoding='utf-8')
    print(
        f'[T2-LOCK] Packets={len(pkt_labels):,} | Flows={len(flow_rows):,} | '
        f'Types={dict(flow_atk_counts)} | LOCK -> {lock_path}',
        flush=True,
    )


if __name__ == '__main__':
    main()
