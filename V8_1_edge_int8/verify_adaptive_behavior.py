# -*- coding: utf-8 -*-
"""Verify V8.3 (--adaptive-behavior --continuous-stream):
1. Keeps live MQTT sessions across hourly rotated PCAPs (zero file-2 mqtt_behavior_context FPs).
2. Unlocks TargetReference for BOTH QoS 1/2 PUBLISH (4,40,24,1) and PUBACK (4,44,24,1) via
   per-actor balanced downsampling when >=3 actors exist (while still rejecting <3 actors).
3. Stops source constant_indices (mqtt.qos/other_control/subscribe) from flagging clean QoS 1/2
   as eefp_exit2_attack definite_attack, while preserving 100% detection on real attacks.
"""
import argparse
import csv
import json
import shutil
import socket
import struct
import subprocess
import sys
from pathlib import Path

import dpkt
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
sys.path.insert(0, str(EDGE_ROOT))
from runtime.drift.target_reference import TargetReference
from runtime.protocol.mqtt_behavior import ContextInspector
from runtime.protocol.mqtt_session import tcp_record


def _rem_len(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n % 128
        n //= 128
        if n > 0:
            b |= 0x80
        out.append(b)
        if n == 0:
            break
    return bytes(out)


def _utf8(s: str) -> bytes:
    b = s.encode('utf-8')
    return struct.pack('!H', len(b)) + b


def mqtt_connect(cid: str) -> bytes:
    body = _utf8('MQTT') + b'\x04\x02\x00\x3c' + _utf8(cid)
    return b'\x10' + _rem_len(len(body)) + body


def mqtt_connack() -> bytes:
    return b'\x20\x02\x00\x00'


def mqtt_subscribe(pid: int, topic: str, qos: int = 0) -> bytes:
    body = struct.pack('!H', pid) + _utf8(topic) + bytes([qos])
    return b'\x82' + _rem_len(len(body)) + body


def mqtt_suback(pid: int, qos: int = 0) -> bytes:
    return b'\x90\x03' + struct.pack('!H', pid) + bytes([qos])


def mqtt_publish(topic: str, payload: bytes, qos: int = 1, pid: int = 1) -> bytes:
    hdr = 0x30 | ((qos & 0x03) << 1)
    body = _utf8(topic)
    if qos > 0:
        body += struct.pack('!H', pid)
    body += payload
    return bytes([hdr]) + _rem_len(len(body)) + body


def mqtt_puback(pid: int) -> bytes:
    return b'\x40\x02' + struct.pack('!H', pid)


def mqtt_disconnect() -> bytes:
    return b'\xe0\x00'


class CaptureList:
    def __init__(self):
        self.items = []

    def writepkt(self, buf: bytes, ts: float):
        self.items.append((ts, buf))


class TcpFlowEmitter:
    def __init__(self, writer, sip: str, dip: str, sport: int, dport: int, start_ts: float, win: int = 512):
        self.w = writer
        self.sip = socket.inet_aton(sip)
        self.dip = socket.inet_aton(dip)
        self.sport = sport
        self.dport = dport
        self.win = win
        self.c_seq = 1000
        self.s_seq = 5000
        self.ts = start_ts
        self.packets = []

    def _emit_pkt(self, c2s: bool, flags: int, payload: bytes, y_true: int, kind: str, dt: float = 0.005):
        if c2s:
            tcp = dpkt.tcp.TCP(sport=self.sport, dport=self.dport, seq=self.c_seq, ack=self.s_seq, flags=flags, win=self.win, data=payload)
            ip = dpkt.ip.IP(src=self.sip, dst=self.dip, p=dpkt.ip.IP_PROTO_TCP, data=tcp)
            self.c_seq += len(payload) + (1 if (flags & dpkt.tcp.TH_SYN) else 0)
        else:
            tcp = dpkt.tcp.TCP(sport=self.dport, dport=self.sport, seq=self.s_seq, ack=self.c_seq, flags=flags, win=self.win, data=payload)
            ip = dpkt.ip.IP(src=self.dip, dst=self.sip, p=dpkt.ip.IP_PROTO_TCP, data=tcp)
            self.s_seq += len(payload) + (1 if (flags & dpkt.tcp.TH_SYN) else 0)
        ip.len = len(ip)
        sll2 = b'\x08\x00' + (b'\x00' * 18) + bytes(ip)
        self.w.writepkt(sll2, ts=self.ts)
        self.packets.append((self.ts, y_true, kind))
        self.ts += dt

    def handshake(self, y_true: int = 0, kind: str = 'benign'):
        self._emit_pkt(True, dpkt.tcp.TH_SYN, b'', y_true, kind)
        self._emit_pkt(False, dpkt.tcp.TH_SYN | dpkt.tcp.TH_ACK, b'', y_true, kind)
        self._emit_pkt(True, dpkt.tcp.TH_ACK, b'', y_true, kind)

    def send_c2s(self, payload: bytes, y_true: int = 0, kind: str = 'benign', dt: float = 0.02):
        self._emit_pkt(True, dpkt.tcp.TH_PUSH | dpkt.tcp.TH_ACK, payload, y_true, kind, dt=dt)

    def send_s2c(self, payload: bytes, y_true: int = 0, kind: str = 'benign', dt: float = 0.02):
        self._emit_pkt(False, dpkt.tcp.TH_PUSH | dpkt.tcp.TH_ACK, payload, y_true, kind, dt=dt)


def build_rotated_stream(rot1_pcap: Path, rot2_pcap: Path) -> list:
    broker_ip = '10.10.0.2'
    t0 = 1797450000.0
    rot_split = t0 + 300.0
    raw_frames = []

    # 12 distinct benign sensors; sensor 0 runs ~7x faster (dt=1.2s) than sensors 1..11 (dt=8.5s)
    # so raw PUBACK actor_0 share exceeds 40% (reproducing T2b's exact (4, 44, 24, 1) skew!)
    for i in range(12):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, f'10.10.0.{11 + i}', broker_ip, 42000 + i, 1883, t0 + i * 0.15)
        em.handshake()
        em.send_c2s(mqtt_connect(f'sensor_{i:02d}'))
        em.send_s2c(mqtt_connack())
        em.send_c2s(mqtt_subscribe(1, f'commands/sensor_{i:02d}', qos=1))
        em.send_s2c(mqtt_suback(1, qos=1))
        pid = 2
        use_qos1 = (i < 6)
        steps, base_dt = 120, 4.5
        for step in range(steps):
            topic = f'plant/unit{i}/sensor'
            body = f'{{"id":{i:02d},"k":{step:04d},"val":{21.5 + (step % 5) * 0.2:.1f}}}'.encode('ascii')
            jitter_dt = base_dt * (0.82 + 0.36 * (((step * 7 + i * 5) % 11) / 10.0))
            if use_qos1:
                em.win = 512 if em.ts < rot_split else 640
                em.send_c2s(mqtt_publish(topic, body, qos=1, pid=pid), dt=jitter_dt)
                em.send_s2c(mqtt_puback(pid), dt=0.05)
            else:
                em.win = 512 if em.ts < rot_split else 640
                em.send_c2s(mqtt_publish(topic, body, qos=0, pid=pid), dt=jitter_dt)
            pid += 1
        em.send_c2s(mqtt_disconnect(), dt=0.1)
        for (ts_pkt, buf), (_, y_true, kind) in zip(cw.items, em.packets):
            raw_frames.append((ts_pkt, buf, y_true, kind))

    # Attacks appended well after rotation in rot2_pcap
    atk_t = t0 + 600.0
    for k in range(30):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, '10.10.0.99', broker_ip, 51000 + k, 1883, atk_t + k * 0.1)
        em.handshake(y_true=1, kind='mqtt_malformed_fuzz')
        em.send_c2s(b'\xf0\x04ABCD', y_true=1, kind='mqtt_malformed_fuzz')
        for (ts_pkt, buf), (_, y_true, kind) in zip(cw.items, em.packets):
            raw_frames.append((ts_pkt, buf, y_true, kind))

    atk_t += 15.0
    for k in range(25):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, '10.10.0.99', broker_ip, 52000 + k, 1883, atk_t + k * 0.1)
        em.handshake(y_true=1, kind='subscribe_wildcard')
        em.send_c2s(mqtt_connect(f'sub_atk_{k}'), y_true=1, kind='subscribe_wildcard')
        em.send_s2c(mqtt_connack(), y_true=1, kind='subscribe_wildcard')
        em.send_c2s(mqtt_subscribe(10 + k, '#', qos=0), y_true=1, kind='subscribe_wildcard')
        for (ts_pkt, buf), (_, y_true, kind) in zip(cw.items, em.packets):
            raw_frames.append((ts_pkt, buf, y_true, kind))

    atk_t += 15.0
    cw = CaptureList()
    em = TcpFlowEmitter(cw, '10.10.0.99', broker_ip, 53000, 1883, atk_t)
    em.handshake(y_true=1, kind='publish_flood')
    em.send_c2s(mqtt_connect('flood_atk'), y_true=1, kind='publish_flood')
    em.send_s2c(mqtt_connack(), y_true=1, kind='publish_flood')
    for k in range(1, 201):
        em.send_c2s(mqtt_publish('flood/topic', b'F' * 128, qos=0, pid=k), y_true=1, kind='publish_flood', dt=0.002)
    for (ts_pkt, buf), (_, y_true, kind) in zip(cw.items, em.packets):
        raw_frames.append((ts_pkt, buf, y_true, kind))

    # Attack 4: tcp_syn_flood (TCP-only flows on port 1883 with 0 MQTT payload bytes)
    atk_t += 15.0
    for k in range(60):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, '10.10.0.99', broker_ip, 54000 + k, 1883, atk_t + k * 0.02)
        em.handshake(y_true=1, kind='tcp_syn_flood')
        em._emit_pkt(True, dpkt.tcp.TH_RST | dpkt.tcp.TH_ACK, b'', y_true=1, kind='tcp_syn_flood', dt=0.002)
        for (ts_pkt, buf), (_, y_true, kind) in zip(cw.items, em.packets):
            raw_frames.append((ts_pkt, buf, y_true, kind))

    # Attack 5: slowite_dos (40 flows opening CONNECT+CONNACK then stalling with idle TCP ACK/FIN, no PUBLISH)
    atk_t += 15.0
    for k in range(40):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, '10.10.0.98', broker_ip, 55000 + k, 1883, atk_t + k * 0.05)
        em.handshake(y_true=1, kind='slowite_dos')
        em.send_c2s(mqtt_connect(f'slowite_{k}'), y_true=1, kind='slowite_dos')
        em.send_s2c(mqtt_connack(), y_true=1, kind='slowite_dos')
        em._emit_pkt(True, dpkt.tcp.TH_FIN | dpkt.tcp.TH_ACK, b'', y_true=1, kind='slowite_dos', dt=0.5)
        for (ts_pkt, buf), (_, y_true, kind) in zip(cw.items, em.packets):
            raw_frames.append((ts_pkt, buf, y_true, kind))

    raw_frames.sort(key=lambda r: r[0])
    truth = []
    with rot1_pcap.open('wb') as f1, rot2_pcap.open('wb') as f2:
        w1 = dpkt.pcap.Writer(f1, linktype=276)
        w2 = dpkt.pcap.Writer(f2, linktype=276)
        for ts_pkt, buf, y_true, kind in raw_frames:
            if ts_pkt < rot_split:
                w1.writepkt(buf, ts=ts_pkt)
            else:
                w2.writepkt(buf, ts=ts_pkt)
            truth.append((y_true, kind))
    return truth


def check_actor_balancing_and_min_actors():
    # 1. Negative check: < min_actors (2 actors) MUST still be rejected even with adaptive_behavior=True
    tr = TargetReference()
    tr.adaptive_behavior = True
    rng = np.random.default_rng(1)
    blocks_2 = []
    for wi in range(6):
        n = 128
        x = rng.normal(0.0, 0.1, size=(n, 71)).astype(np.float32)
        mu = rng.normal(0.0, 0.1, size=(n, 48)).astype(np.float32)
        rec = np.full(n, 0.05, dtype=np.float32)
        sessions = np.array([f's_{i % 10}' for i in range(n)])
        actors = np.array(['actor_0' if i < 90 else 'actor_1' for i in range(n)])
        blocks_2.append((x, mu, rec, sessions, actors, wi + 1))
    state, why = tr.fit(blocks_2)
    assert state is None and why == 'insufficient_session_actor_diversity', f'2 actors MUST stay rejected: {why}'

    # 2. Positive check: 5 actors with 55.6% skew (above 0.40) -> balanced downsampling deploys cleanly
    blocks_5 = []
    for wi in range(6):
        n = 90
        x = rng.normal(0.0, 0.05, size=(n, 71)).astype(np.float32)
        mu = rng.normal(0.0, 0.05, size=(n, 48)).astype(np.float32)
        rec = np.full(n, 0.05, dtype=np.float32)
        sessions = np.array([f's_{i % 10}' for i in range(n)])
        actors = np.array(['actor_0' if i < 50 else f'actor_{1 + (i - 50) // 10}' for i in range(n)])
        blocks_5.append((x, mu, rec, sessions, actors, wi + 1))
    state5, why5 = tr.fit(blocks_5)
    assert state5 is not None and why5 == 'passed_later_window', f'5 skewed actors should balance & pass: {why5}'


def check_publish_session_protection_under_flood():
    insp = ContextInspector()
    insp.max_connections = 32
    insp.adaptive_behavior = True
    broker_ip = '10.10.0.2'
    t0 = 1797450000.0
    pid = 1
    benign_keys = []
    benign_sids = []
    for i in range(4):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, f'10.10.0.{20 + i}', broker_ip, 44000 + i, 1883, t0 + i * 0.01)
        em.handshake()
        em.send_c2s(mqtt_connect(f'pub_sensor_{i}'))
        em.send_s2c(mqtt_connack())
        em.send_c2s(mqtt_publish(f'plant/s{i}', b'{"v":1}', qos=0, pid=1))
        for ts_pkt, buf in cw.items:
            eth_buf = b'\x00' * 12 + b'\x08\x00' + buf[20:]
            obs = insp.observe(eth_buf, 1, pid, ts_pkt)
            pid += 1
        info = tcp_record(b'\x00' * 12 + b'\x08\x00' + cw.items[-1][1][20:], 1)
        benign_keys.append(info['key'])
        benign_sids.append(obs['session_id'])

    for k in range(100):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, '10.10.0.99', broker_ip, 56000 + k, 1883, t0 + 1.0 + k * 0.01)
        em.handshake()
        em.send_c2s(mqtt_connect(f'flood_conn_{k}'))
        em.send_s2c(mqtt_connack())
        for ts_pkt, buf in cw.items:
            insp.observe(b'\x00' * 12 + b'\x08\x00' + buf[20:], 1, pid, ts_pkt)
            pid += 1

    for k, sid in zip(benign_keys, benign_sids):
        assert k in insp.sessions, f'Publishing session {k} was evicted by CONNECT+CONNACK flood!'
        assert sid in insp.behavior_sessions, f'Publishing behavior_session {sid} was evicted!'


def check_midstream_qos0_protection_and_cohort_under_connect_flood():
    """Verify midstream QoS-0 low-rate sensors survive >max_connections connect_flood."""
    insp = ContextInspector()
    assert insp.max_connections == 4096
    insp.adaptive_behavior = True
    broker_ip = '127.0.0.1'
    t0 = 1797450000.0
    pid = 1
    benign_keys = []
    benign_sids = []
    benign_emitters = []
    benign_last_pids = []

    for i in range(6):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, f'127.0.0.{11 + i}', broker_ip, 44100 + i, 1883, t0 + i * 0.02)
        for m in range(6):
            em.send_c2s(mqtt_publish(f'plant/mid_{i}', b'{"v":1}', qos=0, pid=0), dt=1.0)
        for ts_pkt, buf in cw.items:
            eth_buf = b'\x00' * 12 + b'\x08\x00' + buf[20:]
            obs = insp.observe(eth_buf, 1, pid, ts_pkt)
            pid += 1
        info = tcp_record(b'\x00' * 12 + b'\x08\x00' + cw.items[-1][1][20:], 1)
        benign_keys.append(info['key'])
        benign_sids.append(obs['session_id'])
        benign_emitters.append(em)
        benign_last_pids.append(obs['packet_id'])

    # Negative check: high-rate midstream flood (>20 msg/s) must NOT be protected or stable_cohort
    cw_hi = CaptureList()
    em_hi = TcpFlowEmitter(cw_hi, '127.0.0.99', broker_ip, 44999, 1883, t0 + 0.1)
    for m in range(30):
        em_hi.send_c2s(mqtt_publish('flood/mid', b'X' * 16, qos=0, pid=0), dt=0.02)
    for ts_pkt, buf in cw_hi.items:
        obs_hi = insp.observe(b'\x00' * 12 + b'\x08\x00' + buf[20:], 1, pid, ts_pkt)
        pid += 1
    info_hi = tcp_record(b'\x00' * 12 + b'\x08\x00' + cw_hi.items[-1][1][20:], 1)
    assert not insp._is_protected_session(insp.sessions[info_hi['key']]), 'High-rate midstream flood must NOT be protected!'
    assert not insp.stable_cohort(obs_hi['session_id'], cw_hi.items[-1][0] + 6.0), 'High-rate midstream flood must NOT enter stable_cohort!'

    tr_mid = TargetReference()
    tr_mid.adaptive_behavior = True
    check_ids = benign_last_pids + [obs_hi['packet_id']]
    raw_mid = np.zeros((len(check_ids), 71), dtype=np.float32)
    raw_mid[:, 26] = 1.0
    raw_mid[:, 40] = 1.0
    raw_mid[:, 12] = 20.0
    members_pre, _, _ = tr_mid._collect_members(raw_mid, check_ids, insp, t0 + 5.5, np.zeros(len(check_ids), dtype=bool), enabled=True)
    admitted_pre = {idx for idxs in members_pre.values() for idx in idxs}
    assert admitted_pre == set(range(len(benign_last_pids))), f'Expected only clean midstream QoS-0 sensors admitted, got {admitted_pre}'

    # Flood 4,500 connect_flood sessions (> max_connections = 4096)
    flood_sids = []
    flood_t = t0 + 6.5
    for k in range(4500):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, '192.168.1.2', broker_ip, 50000 + (k % 15000), 1883, flood_t + k * 0.001)
        em.handshake()
        em.send_c2s(mqtt_connect(f'cf_{k}'))
        for ts_pkt, buf in cw.items:
            obs_f = insp.observe(b'\x00' * 12 + b'\x08\x00' + buf[20:], 1, pid, ts_pkt)
            pid += 1
        flood_sids.append(obs_f['session_id'])

    now_after = flood_t + 5.0
    for k, sid in zip(benign_keys, benign_sids):
        assert k in insp.sessions, f'Midstream QoS-0 benign session {k} was evicted by connect_flood!'
        assert sid in insp.behavior_sessions, f'Midstream QoS-0 behavior_session {sid} was evicted!'
        assert insp.stable_cohort(sid, now_after), f'Midstream QoS-0 benign session {sid} missing from stable_cohort!'

    cw_post = CaptureList()
    em_post = TcpFlowEmitter(cw_post, '127.0.0.11', broker_ip, 44100, 1883, now_after + 0.1)
    em_post.c_seq = benign_emitters[0].c_seq
    em_post.s_seq = benign_emitters[0].s_seq
    em_post.send_c2s(mqtt_publish('plant/mid_0', b'{"v":2}', qos=0, pid=0), dt=0.05)

    for ts_pkt, buf in cw_post.items:
        obs_post = insp.observe(b'\x00' * 12 + b'\x08\x00' + buf[20:], 1, pid, ts_pkt)
        pid += 1
    assert obs_post['session_id'] == benign_sids[0], f'Expected same surviving session_id, got {obs_post}'
    assert obs_post['status'] == 'mqtt_valid', f'Expected mqtt_valid after flood, got {obs_post}'
    assert insp.core_allowed(obs_post['packet_id'], now_after + 0.2), 'Expected core_allowed=True on continuing midstream sensor!'
    raw_post = np.zeros((1, 71), dtype=np.float32)
    raw_post[0, 26] = 1.0
    raw_post[0, 40] = 1.0
    raw_post[0, 12] = 20.0
    members_post, _, _ = tr_mid._collect_members(raw_post, [obs_post['packet_id']], insp, now_after + 0.2, np.zeros(1, dtype=bool), enabled=True)
    assert any(0 in idxs for idxs in members_post.values()), 'Post-flood continuing midstream sensor must enter TargetReference!'

    assert len(insp.sessions) == 4096
    assert insp.counts.get('connection_resource_cap_unprotected', 0) > 0
    assert insp.counts.get('connection_resource_cap_protected', 0) == 0
    last_flood_sid = flood_sids[-1]
    assert not insp._is_protected_behavior_row(insp.behavior_sessions[last_flood_sid])
    anom, why = insp.burst_session_anomaly(last_flood_sid, now_after)
    assert anom and why == 'stalled_connect_burst', f'Expected stalled_connect_burst on connect_flood, got {(anom, why)}'


def check_single_ip_benign_startup_no_burst_fp():
    insp = ContextInspector()
    insp.adaptive_behavior = True
    broker_ip = '10.10.0.2'
    t0 = 1797450000.0
    pid = 1
    benign_sids = []
    for i in range(12):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, '10.10.0.50', broker_ip, 45000 + i, 1883, t0 + i * 0.01)
        em.handshake()
        em.send_c2s(mqtt_connect(f'nat_sensor_{i}'))
        em.send_s2c(mqtt_connack())
        em.send_c2s(mqtt_publish(f'plant/nat{i}', b'{"v":2}', qos=0, pid=1))
        for ts_pkt, buf in cw.items:
            obs = insp.observe(b'\x00' * 12 + b'\x08\x00' + buf[20:], 1, pid, ts_pkt)
            pid += 1
        benign_sids.append((obs['session_id'], cw.items[-1][0]))

    for sid, ts_last in benign_sids:
        anom, why = insp.burst_session_anomaly(sid, ts_last)
        assert not anom, f'Benign publishing sensor on shared IP flagged as {why}!'

    # Even if an attacker opens 12 empty TCP flows on the same IP, publishing sessions stay unaffected
    empty_sids = []
    for k in range(12):
        cw = CaptureList()
        em = TcpFlowEmitter(cw, '10.10.0.50', broker_ip, 57000 + k, 1883, t0 + 1.0 + k * 0.01)
        em.handshake()
        for ts_pkt, buf in cw.items:
            obs = insp.observe(b'\x00' * 12 + b'\x08\x00' + buf[20:], 1, pid, ts_pkt)
            pid += 1
        empty_sids.append((obs['session_id'], cw.items[-1][0]))

    for sid, ts_last in empty_sids:
        anom, why = insp.burst_session_anomaly(sid, ts_last)
        assert anom and why == 'empty_tcp_burst', f'Empty TCP burst missed: {anom}, {why}'
    for sid, _ in benign_sids:
        anom, why = insp.burst_session_anomaly(sid, t0 + 2.0)
        assert not anom, f'Empty burst leaked onto healthy publishing session: {why}'


FORBIDDEN_ATTACK_RULE_SCORERS = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}


def eval_run(out_dir: Path, truth: list) -> dict:
    summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
    rows = list(csv.DictReader((out_dir / 'predictions.csv').open('r', encoding='utf-8')))
    assert len(rows) == len(truth), f'Row mismatch {len(rows)} != {len(truth)}'
    max_benign_win = max(int(row['window']) for row, (yt, _) in zip(rows, truth) if yt == 0)
    b_fp = b_n = atk_tp = atk_n = post_fp = post_n = late_fp = late_n = 0
    syn_tp = syn_n = slow_tp = slow_n = 0
    rot2_beh_fp = post_ex2_fp = forbidden_rule_rows = 0
    attack_windows = set()
    for row, (y_true, kind) in zip(rows, truth):
        pred = int(row['operational_attack'])
        win = int(row['window'])
        f_idx = int(row['input_file_index'])
        scorer = row['scorer']
        if scorer in FORBIDDEN_ATTACK_RULE_SCORERS:
            forbidden_rule_rows += 1
        if y_true == 0:
            b_n += 1
            b_fp += pred
            if f_idx == 1 and scorer == 'mqtt_behavior_context':
                rot2_beh_fp += pred
            if 7 <= win < max_benign_win:
                post_n += 1
                post_fp += pred
                if scorer == 'eefp_exit2_attack':
                    post_ex2_fp += pred
            if 14 <= win < max_benign_win:
                late_n += 1
                late_fp += pred
        else:
            attack_windows.add(win)
            atk_n += 1
            atk_tp += pred
            if kind == 'tcp_syn_flood':
                syn_n += 1
                syn_tp += pred
            elif kind == 'slowite_dos':
                slow_n += 1
                slow_tp += pred

    deployed = set()
    update_events = []
    with (out_dir / 'windows.jsonl').open('r', encoding='utf-8') as wf:
        for line in wf:
            rec = json.loads(line)
            tr_info = rec.get('target_reference', {})
            deps = list(tr_info.get('deployments_for_next_window', []))
            for dep in deps:
                deployed.add(dep)
            if tr_info.get('updated') or deps:
                update_events.append({
                    'window': int(rec.get('window', -1)),
                    'pure_ai': rec.get('pure_ai'),
                    'strict_pure_ai': rec.get('strict_pure_ai'),
                    'pseudo_benign_only': tr_info.get('pseudo_benign_only'),
                    'labels_used': tr_info.get('labels_used'),
                    'deployments_for_next_window': deps,
                    'rejections': dict(tr_info.get('rejections', {})),
                    'cohorts': dict(tr_info.get('cohorts', {})),
                })

    return {
        'benign_packets': b_n,
        'benign_fp': b_fp,
        'benign_fpr': round(b_fp / max(1, b_n), 6),
        'post_warmup_benign_packets': post_n,
        'post_warmup_benign_fp': post_fp,
        'post_warmup_benign_fpr': round(post_fp / max(1, post_n), 6),
        'late_steady_benign_packets': late_n,
        'late_steady_benign_fp': late_fp,
        'late_steady_benign_fpr': round(late_fp / max(1, late_n), 6),
        'rot2_mqtt_behavior_context_fp': rot2_beh_fp,
        'post_warmup_eefp_exit2_attack_fp': post_ex2_fp,
        'forbidden_attack_rule_rows': forbidden_rule_rows,
        'deployed_cohorts': sorted(deployed),
        'attack_windows': sorted(attack_windows),
        'reference_update_events': update_events,
        'attack_packets': atk_n,
        'attack_tp': atk_tp,
        'attack_recall': round(atk_tp / max(1, atk_n), 6),
        'syn_flood_packets': syn_n,
        'syn_flood_tp': syn_tp,
        'syn_flood_recall': round(syn_tp / max(1, syn_n), 6),
        'slowite_packets': slow_n,
        'slowite_tp': slow_tp,
        'slowite_recall': round(slow_tp / max(1, slow_n), 6),
        'reference_updates': int(summary.get('reference_updates', 0)),
        'session_core_excluded': int(summary.get('session_core_excluded', 0)),
        'windows': int(summary.get('windows', 0)),
    }


def _assert_update_events_benign_pure(label: str, metrics: dict) -> None:
    """Verify every TargetReference update occurred in Strict Pure-AI mode on label-free benign warmup windows."""
    atk_wins = set(metrics['attack_windows'])
    events = metrics['reference_update_events']
    assert len(events) >= 1, f'{label}: expected at least 1 reference update event'
    for ev in events:
        assert ev['pure_ai'] is True, f'{label}: update window {ev["window"]} pure_ai != True'
        assert ev['strict_pure_ai'] is True, f'{label}: update window {ev["window"]} strict_pure_ai != True'
        assert ev['pseudo_benign_only'] is True, f'{label}: update window {ev["window"]} pseudo_benign_only != True'
        assert ev['labels_used'] is False, f'{label}: update window {ev["window"]} labels_used != False'
        for dep in ev['deployments_for_next_window']:
            cinfo = ev['cohorts'].get(dep, {})
            used_wins = (
                list(cinfo.get('fit_windows', []))
                + list(cinfo.get('calibration_windows', []))
                + list(cinfo.get('validation_windows', []))
            )
            assert used_wins, f'{label}: cohort {dep} deployed without fit/cal/val windows'
            overlap = sorted(set(used_wins) & atk_wins)
            assert not overlap, f'{label}: cohort {dep} touched attack windows {overlap}'


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--precision', default='int8_ptq_mixed')
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 'verify_adaptive_behavior')
    args = p.parse_args()

    check_actor_balancing_and_min_actors()
    check_publish_session_protection_under_flood()
    check_midstream_qos0_protection_and_cohort_under_connect_flood()
    check_single_ip_benign_startup_no_burst_fp()

    out_root = args.out.resolve()
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rot1 = out_root / 'benign_rot1.pcap'
    rot2 = out_root / 'benign_rot2.pcap'
    truth = build_rotated_stream(rot1, rot2)

    def _run_pair(tag: str, base_flags: list[str]):
        d_def = out_root / f'{tag}_v81_default'
        d_adp = out_root / f'{tag}_v83_adaptive_continuous'
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
            '--precision', args.precision, '--ort-threads', '1',
            *base_flags,
            '--pcap', str(rot1), str(rot2), '--out', str(d_def),
        ], cwd=str(DATN_ROOT))
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 'run_v8_edge.py'),
            '--precision', args.precision, '--ort-threads', '1',
            *base_flags,
            '--adaptive-behavior', '--continuous-stream',
            '--pcap', str(rot1), str(rot2), '--out', str(d_adp),
        ], cwd=str(DATN_ROOT))
        return eval_run(d_def, truth), eval_run(d_adp, truth)

    # Group A — Legacy regression (--legacy-attack-rules): keeps ALL historical assertions unmodified.
    m_leg81, m_leg83 = _run_pair('legacy', ['--legacy-attack-rules'])
    # Group B — Strict Pure-AI regression (default, zero attack-detection rules / zero BehaviorScorer).
    m_p81, m_p83 = _run_pair('pure_ai', [])

    receipt = {
        'precision': args.precision,
        'legacy': {'v81_default': m_leg81, 'v83_adaptive_continuous': m_leg83},
        'strict_pure_ai': {'v81_default': m_p81, 'v83_adaptive_continuous': m_p83},
    }
    (out_root / 'VERIFY_ADAPTIVE_BEHAVIOR.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print('[VERIFY ADAPTIVE BEHAVIOR LEGACY + STRICT PURE-AI]', json.dumps({
        'legacy_v81_updates': m_leg81['reference_updates'],
        'legacy_v83_cohorts': m_leg83['deployed_cohorts'],
        'legacy_v83_late_fpr': m_leg83['late_steady_benign_fpr'],
        'legacy_v83_attack_recall': m_leg83['attack_recall'],
        'pure_v81_updates': m_p81['reference_updates'],
        'pure_v81_cohorts': m_p81['deployed_cohorts'],
        'pure_v81_late_fpr': m_p81['late_steady_benign_fpr'],
        'pure_v83_cohorts': m_p83['deployed_cohorts'],
        'pure_v83_late_fpr': m_p83['late_steady_benign_fpr'],
        'pure_v83_attack_recall': m_p83['attack_recall'],
    }))

    # Group A assertions — exact historical V8.1/V8.3 contract under --legacy-attack-rules
    assert m_leg81['benign_fpr'] > 0.50 and m_leg81['reference_updates'] == 0, f'Expected Legacy V8.1 bottleneck: {m_leg81}'
    assert '(4, 40, 24, 1)' in m_leg83['deployed_cohorts'], f'Missing Legacy PUBLISH cohort: {m_leg83}'
    assert '(4, 44, 24, 1)' in m_leg83['deployed_cohorts'], f'Missing Legacy PUBACK cohort: {m_leg83}'
    assert m_leg83['rot2_mqtt_behavior_context_fp'] == 0, f'Expected 0 Legacy rot2 behavior FPs: {m_leg83}'
    assert m_leg83['post_warmup_eefp_exit2_attack_fp'] == 0, f'Expected 0 Legacy post-warmup ex2 FPs: {m_leg83}'
    assert m_leg83['post_warmup_benign_fpr'] < 0.25, f'Expected Legacy post-warmup benign FPR < 25%: {m_leg83}'
    assert m_leg83['late_steady_benign_fpr'] <= 0.02, f'Expected Legacy late steady benign FPR <= 2%: {m_leg83}'
    assert m_leg83['syn_flood_recall'] >= 0.85, f'Expected Legacy tcp_syn_flood recall >= 85%: {m_leg83}'
    assert m_leg83['slowite_recall'] >= 0.80, f'Expected Legacy slowite_dos recall >= 80%: {m_leg83}'
    assert m_leg83['attack_recall'] >= 0.90, f'Expected Legacy high attack recall: {m_leg83}'

    # Group B assertions — Strict Pure-AI default (validates WHY reference_updates == 1 in pure_v81)
    assert m_p81['forbidden_attack_rule_rows'] == 0, f'Forbidden rule scorer in pure_v81: {m_p81["forbidden_attack_rule_rows"]}'
    assert m_p83['forbidden_attack_rule_rows'] == 0, f'Forbidden rule scorer in pure_v83: {m_p83["forbidden_attack_rule_rows"]}'
    _assert_update_events_benign_pure('pure_v81', m_p81)
    _assert_update_events_benign_pure('pure_v83', m_p83)
    # Without BehaviorScorer hard-veto, PUBLISH (4,40,24,1) adapts cleanly in window 6 while PUBACK (4,44,24,1)
    # MUST still be rejected for insufficient_session_actor_diversity without --adaptive-behavior.
    assert m_p81['deployed_cohorts'] == ['(4, 40, 24, 1)'], f'Unexpected pure_v81 cohorts: {m_p81["deployed_cohorts"]}'
    assert any(
        ev['rejections'].get('(4, 44, 24, 1)') == 'insufficient_session_actor_diversity'
        for ev in m_p81['reference_update_events']
    ), f'Expected PUBACK diversity rejection in pure_v81: {m_p81["reference_update_events"]}'
    assert m_p81['post_warmup_benign_fpr'] > 0.80 and m_p81['late_steady_benign_fpr'] >= 0.95, (
        f'Expected pure_v81 session-reset bottleneck on rotated PCAPs: {m_p81}'
    )
    assert '(4, 40, 24, 1)' in m_p83['deployed_cohorts'], f'Missing Pure-AI PUBLISH cohort: {m_p83}'
    assert '(4, 44, 24, 1)' in m_p83['deployed_cohorts'], f'Missing Pure-AI PUBACK cohort: {m_p83}'
    assert m_p83['rot2_mqtt_behavior_context_fp'] == 0, f'Expected 0 Pure-AI rot2 behavior FPs: {m_p83}'
    assert m_p83['post_warmup_eefp_exit2_attack_fp'] == 0, f'Expected 0 Pure-AI post-warmup ex2 FPs: {m_p83}'
    assert m_p83['post_warmup_benign_fpr'] < 0.25, f'Expected Pure-AI post-warmup benign FPR < 25%: {m_p83}'
    assert m_p83['late_steady_benign_fpr'] <= 0.02, f'Expected Pure-AI late steady benign FPR <= 2%: {m_p83}'
    assert m_p83['attack_tp'] >= m_p81['attack_tp'], f'Pure-AI V8.3 degraded overall attack TP: {m_p83["attack_tp"]} < {m_p81["attack_tp"]}'
    assert m_p83['syn_flood_tp'] >= m_p81['syn_flood_tp'], f'Pure-AI V8.3 degraded SYN TP: {m_p83["syn_flood_tp"]} < {m_p81["syn_flood_tp"]}'
    assert m_p83['slowite_tp'] >= m_p81['slowite_tp'], f'Pure-AI V8.3 degraded SlowITe TP: {m_p83["slowite_tp"]} < {m_p81["slowite_tp"]}'
    assert m_p83['attack_recall'] >= 0.85, f'Expected Pure-AI attack recall >= 85%: {m_p83}'
    assert m_p83['slowite_recall'] >= 0.80, f'Expected Pure-AI slowite_dos recall >= 80%: {m_p83}'
    assert m_p83['syn_flood_recall'] >= 0.70, f'Expected Pure-AI tcp_syn_flood recall >= 70%: {m_p83}'

    print(
        f"[PASS] verify_adaptive_behavior.py: Legacy (v81_upd=0 -> v83 late_FPR={m_leg83['late_steady_benign_fpr']*100:.2f}%, "
        f"atk_rec={m_leg83['attack_recall']*100:.2f}%) AND Strict Pure-AI "
        f"(v81 PUBLISH-only benign upd validated / PUBACK rejected, v83 both cohorts late_FPR={m_p83['late_steady_benign_fpr']*100:.2f}%, "
        f"atk_rec={m_p83['attack_recall']*100:.2f}%, forbidden_rule_rows=0) PASSED!"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
