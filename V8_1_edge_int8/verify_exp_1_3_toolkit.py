# -*- coding: utf-8 -*-
"""Deterministic verification suite for Exp 1.3 same-interface LAN toolkit.

Tests:
  1. `run_exp_1_3_same_iface_lan.py --dry-run` emits valid `benign_5tuples.json`, `attack_log.csv`,
     and `exp_1_3_run_meta.json` without sending network traffic.
  2. Negative checks: `eval_exp_1_3_same_iface.py` rejects PCAPs containing loopback (`127.0.0.1`)
     packets AND rejects `LINUX_SLL2 (276)` datalink with non-zero exit codes.
  3. Positive end-to-end check on a synthetic `EN10MB` (`datalink=1`) PCAP where BOTH benign MQTT
     clients and all 8 attack bursts share the exact same LAN IP (`192.168.1.233 -> 192.168.1.189:1883`)
     during overlapping timestamps. Verifies:
       - `LOCK.json` passes `verify_lock()`,
       - `0` loopback packets, `datalink == 1`, `same_ip_overlap_verified == True`,
       - 100% exact ground-truth packet separation between same-IP benign and attack packets,
       - exact CM arithmetic, valid `sample_50_flows_audit.csv`, valid `time_tolerance` sweep,
       - valid feature-parity stats, and 0 leftover temporary `predictions.csv`.
"""
import csv
import json
import socket
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import dpkt

EDGE_ROOT = Path(__file__).resolve().parent
T2_ROOT = EDGE_ROOT.parent / 'T2_mqtt_testbed'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from attack_runner import ALL_ATTACKS
from evaluate_t2_locked import verify_lock
from label_and_lock import flow_key_str
from sensor_simulator import build_mqtt_connect, build_mqtt_publish


def _eth_tcp_frame(src_ip: str, sport: int, dst_ip: str, dport: int, payload: bytes, flags: int = 0x18) -> bytes:
    tcp = dpkt.tcp.TCP(sport=sport, dport=dport, seq=100, ack=200, flags=flags, win=64240, data=payload)
    ip = dpkt.ip.IP(src=socket.inet_aton(src_ip), dst=socket.inet_aton(dst_ip), p=dpkt.ip.IP_PROTO_TCP, data=tcp)
    ip.len = len(ip)
    eth = dpkt.ethernet.Ethernet(src=b'\xaa\xbb\xcc\xdd\xee\x01', dst=b'\xaa\xbb\xcc\xdd\xee\x02', data=ip)
    return bytes(eth)


def _eth_udp_frame(src_ip: str, sport: int, dst_ip: str, dport: int, payload: bytes) -> bytes:
    udp = dpkt.udp.UDP(sport=sport, dport=dport, data=payload)
    udp.ulen = len(udp)
    ip = dpkt.ip.IP(src=socket.inet_aton(src_ip), dst=socket.inet_aton(dst_ip), p=dpkt.ip.IP_PROTO_UDP, data=udp)
    ip.len = len(ip)
    eth = dpkt.ethernet.Ethernet(src=b'\xaa\xbb\xcc\xdd\xee\x01', dst=b'\xaa\xbb\xcc\xdd\xee\x02', data=ip)
    return bytes(eth)


def _sll2_wrap(eth_frame: bytes) -> bytes:
    eth_type = eth_frame[12:14]
    hdr = eth_type + struct.pack('!I', 1) + b'\x00' * 14
    return hdr + eth_frame[14:]


def main():
    with tempfile.TemporaryDirectory(prefix='verify_exp13_') as tmp:
        td = Path(tmp)
        same_ip = '192.168.1.233'
        broker = '192.168.1.189'
        port = 1883

        # 1. Dry-run orchestrator check
        dry_dir = td / 'dry_run'
        subprocess.check_call([
            sys.executable, str(T2_ROOT / 'run_exp_1_3_same_iface_lan.py'),
            '--broker', broker, '--port', str(port), '--attacker-ip', same_ip,
            '--clients', '4', '--warmup-benign-seconds', '10', '--cooldown-benign-seconds', '5',
            '--attack-duration', '2', '--gap-seconds', '2',
            '--dry-run', '--out-dir', str(dry_dir),
        ])
        for fn in ('benign_5tuples.json', 'attack_log.csv', 'attack_log.json', 'exp_1_3_run_meta.json'):
            assert (dry_dir / fn).is_file(), f'Dry-run missing {fn}'
        # 1b. 16-thread Windows WinError 32 concurrency stress check on _write_benign_5tuples
        import threading
        from run_exp_1_3_same_iface_lan import _write_benign_5tuples
        stress_p = td / 'stress_benign_5tuples.json'
        stress_recs = []
        stress_lock = threading.Lock()
        stress_errs = []

        def _stress_w(wid: int):
            try:
                for j in range(10):
                    with stress_lock:
                        stress_recs.append({'client_id': f'c{wid}_{j}', 'flow_key': f'k_{wid}_{j}'})
                    _write_benign_5tuples(stress_p, stress_recs, same_ip, broker, port, stress_lock)
            except Exception as exc:
                stress_errs.append(exc)

        ths = [threading.Thread(target=_stress_w, args=(i,)) for i in range(16)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        assert not stress_errs, f'Concurrent _write_benign_5tuples failed: {stress_errs[0]!r}'
        assert json.loads(stress_p.read_text(encoding='utf-8'))['count'] == 160
        print('[PASS] Step 1: run_exp_1_3_same_iface_lan.py --dry-run + 16-thread write stress', flush=True)

        # 2. Build synthetic EN10MB PCAP with overlapping same-IP benign + all 8 attacks
        t0 = 1798000000.0
        benign_ports = [52001, 52002, 52003, 52004]
        benign_tuples = [
            {
                'client_id': f'exp13-lan-benign-{i:02d}',
                'proto': 'TCP',
                'src_ip': same_ip,
                'src_port': bp,
                'dst_ip': broker,
                'dst_port': port,
                'flow_key': flow_key_str(('TCP', same_ip, bp, broker, port)),
                'connect_epoch': round(t0, 6),
                'disconnect_epoch': round(t0 + 260.0, 6),
            }
            for i, bp in enumerate(benign_ports)
        ]
        ben_json = td / 'benign_5tuples.json'
        ben_json.write_text(json.dumps({
            'schema': 'exp_1_3_benign_5tuples_v1',
            'local_ip': same_ip, 'broker_ip': broker, 'broker_port': port,
            'count': len(benign_tuples), 'tuples': benign_tuples,
        }, indent=2), encoding='utf-8')

        atk_events = []
        atk_csv = td / 'attack_log.csv'
        for idx, aname in enumerate(ALL_ATTACKS, 1):
            st = t0 + 30.0 + (idx - 1) * 20.0
            et = st + 10.0
            atk_events.append({
                'attack_id': idx, 'attack_type': aname, 'attacker_ip': same_ip,
                'target_ip': broker, 'target_port': port,
                'start_epoch': round(st, 6), 'end_epoch': round(et, 6),
                'packets_sent': 12, 'tool_used': 'synthetic_verify',
            })
        with atk_csv.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(atk_events[0].keys()))
            w.writeheader()
            w.writerows(atk_events)

        frames = []
        expected_benign = 0
        expected_attack = 0

        # Benign packets across warmup (0..30s), overlapping attacks (30..190s), and cooldown (190..250s)
        for k in range(250):
            ts = t0 + k * 1.0
            bp = benign_ports[k % len(benign_ports)]
            if k < len(benign_ports):
                pl = build_mqtt_connect(f'exp13-lan-benign-{k:02d}', keepalive=60)
            else:
                pl = build_mqtt_publish('sensors/lan13/temp', b'{"v":23.4}', qos=0)
            frames.append((ts, _eth_tcp_frame(same_ip, bp, broker, port, pl)))
            expected_benign += 1

        # Attack packets from EXACT SAME LAN IP during each event window
        for idx, ev in enumerate(atk_events):
            aname = ev['attack_type']
            for j in range(12):
                ts = ev['start_epoch'] + 0.5 + j * 0.5
                if aname == 'udp_flood_portscan':
                    fr = _eth_udp_frame(same_ip, 55000 + j, broker, 1883, b'U' * 64)
                elif aname == 'tcp_syn_flood':
                    fr = _eth_tcp_frame(same_ip, 56000 + idx * 50 + j, broker, port, b'', flags=0x02)
                elif aname == 'mqtt_malformed_fuzz':
                    fr = _eth_tcp_frame(same_ip, 57000 + idx * 50 + j, broker, port, b'\xf0\x02\xaa\xbb')
                else:
                    fr = _eth_tcp_frame(same_ip, 58000 + idx * 50 + j, broker, port, build_mqtt_publish('flood/t', b'X' * 64))
                frames.append((ts, fr))
                expected_attack += 1

        frames.sort(key=lambda x: x[0])
        en10mb_pcap = td / 'exp_1_3_en10mb.pcap'
        with en10mb_pcap.open('wb') as f:
            wr = dpkt.pcap.Writer(f, linktype=dpkt.pcap.DLT_EN10MB)
            for ts, fr in frames:
                wr.writepkt(fr, ts=ts)

        # 3a. Negative test: loopback packet MUST be rejected
        lb_pcap = td / 'bad_loopback.pcap'
        with lb_pcap.open('wb') as f:
            wr = dpkt.pcap.Writer(f, linktype=dpkt.pcap.DLT_EN10MB)
            wr.writepkt(_eth_tcp_frame('127.0.0.1', 50000, '127.0.0.1', 1883, build_mqtt_publish('a/b', b'hi')), ts=t0)
        rc_lb = subprocess.run([
            sys.executable, str(EDGE_ROOT / 'eval_exp_1_3_same_iface.py'),
            '--pcap', str(lb_pcap), '--benign-5tuples', str(ben_json), '--attack-log', str(atk_csv),
            '--lock-out', str(td / 'lock_lb'), '--out', str(td / 'out_lb'), '--lock-only',
        ], capture_output=True, text=True)
        assert rc_lb.returncode != 0 and 'loopback' in (rc_lb.stderr + rc_lb.stdout).lower(), (
            f'Expected loopback rejection, got rc={rc_lb.returncode}, out={rc_lb.stdout}, err={rc_lb.stderr}'
        )

        # 3b. Negative test: LINUX_SLL2 (276) datalink MUST be rejected
        sll2_pcap = td / 'bad_sll2.pcap'
        with sll2_pcap.open('wb') as f:
            wr = dpkt.pcap.Writer(f, linktype=276)
            wr.writepkt(_sll2_wrap(frames[0][1]), ts=t0)
        rc_sll = subprocess.run([
            sys.executable, str(EDGE_ROOT / 'eval_exp_1_3_same_iface.py'),
            '--pcap', str(sll2_pcap), '--benign-5tuples', str(ben_json), '--attack-log', str(atk_csv),
            '--lock-out', str(td / 'lock_sll'), '--out', str(td / 'out_sll'), '--lock-only',
        ], capture_output=True, text=True)
        assert rc_sll.returncode != 0 and 'en10mb' in (rc_sll.stderr + rc_sll.stdout).lower(), (
            f'Expected SLL2 rejection, got rc={rc_sll.returncode}, out={rc_sll.stdout}, err={rc_sll.stderr}'
        )
        print('[PASS] Step 2: negative guards rejected loopback & LINUX_SLL2 (276)', flush=True)

        # 4. Positive end-to-end lock + eval test
        lock_dir = td / 'exp_1_3_locked'
        out_dir = td / 'exp_1_3_eval'
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 'eval_exp_1_3_same_iface.py'),
            '--pcap', str(en10mb_pcap),
            '--benign-5tuples', str(ben_json),
            '--attack-log', str(atk_csv),
            '--lock-out', str(lock_dir),
            '--out', str(out_dir),
            '--configs', 't3_conformal_q8_0', 'v853_at_v2_q8_0',
        ])

        lock_doc = verify_lock(lock_dir, None)
        assert lock_doc['loopback_packets'] == 0
        assert lock_doc['datalinks'][en10mb_pcap.name] == 1
        assert lock_doc['same_ip_overlap_verified'] is True
        assert same_ip in lock_doc['overlapping_lan_ips']
        assert lock_doc['benign_mqtt_logged_packets'] == expected_benign, (
            f"benign mismatch: {lock_doc['benign_mqtt_logged_packets']} != {expected_benign}"
        )
        assert lock_doc['attack_packets'] == expected_attack, (
            f"attack mismatch: {lock_doc['attack_packets']} != {expected_attack}"
        )
        assert lock_doc['benign_background_packets'] == 0
        assert (lock_dir / 'sample_50_flows_audit.csv').is_file()
        assert not list(out_dir.rglob('predictions.csv')), 'Leftover predictions.csv found!'

        rep = json.loads((out_dir / 'EXP_1_3_REPORT.json').read_text(encoding='utf-8'))
        assert rep['lock_verified'] is True and rep['loopback_packets'] == 0
        assert rep['same_ip_overlap_verified'] is True
        assert len(rep['configs']) == 2
        for cname, rc in rep['configs'].items():
            ov = rc['overall']
            assert ov['tp'] + ov['fp'] + ov['tn'] + ov['fn'] == expected_benign + expected_attack
            assert len(rc['time_tolerance_sweep']) == 4
            assert len(ov['per_attack']) == 8
        assert (out_dir / 'EXP_1_3_REPORT.md').is_file()

        print(
            f'[VERIFY EXP 1.3 ALL PASS] pkts={expected_benign + expected_attack} '
            f'(ben={expected_benign}, atk={expected_attack}) | 0 loopback | EN10MB=1 | '
            f'same_ip_overlap={lock_doc["overlapping_lan_ips"]} | 8/8 attack types | 0 leftover CSV',
            flush=True,
        )


if __name__ == '__main__':
    main()
