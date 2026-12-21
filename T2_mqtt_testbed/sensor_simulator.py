# -*- coding: utf-8 -*-
"""T2 Benign MQTT Sensor Simulator (default 14 hours, 12+ diverse IoT clients).

Simulates realistic benign IoT telemetry with:
  - >= 10 independent sensor clients (temp, humidity, pressure, power, valve, vibration, ...)
  - Diverse MQTT QoS levels (0, 1, 2), varied publish intervals (0.5s - 15s) with diurnal jitter
  - Subscriber clients listening on sensor topics
  - Periodic clean DISCONNECT + reconnect cycles to mirror real Wi-Fi/edge restarts
Uses paho-mqtt if available, with a built-in pure-Python MQTT 3.1.1 TCP fallback.
"""
import argparse
import json
import math
import random
import socket
import struct
import threading
import time
from pathlib import Path

try:
    import paho.mqtt.client as mqtt_paho
except ImportError:
    mqtt_paho = None


def _encode_rem_len(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n % 128
        n //= 128
        if n > 0:
            byte |= 0x80
        out.append(byte)
        if n == 0:
            break
    return bytes(out)


def _utf8(s: str) -> bytes:
    b = s.encode('utf-8')
    return struct.pack('!H', len(b)) + b


def build_mqtt_connect(client_id: str, keepalive: int = 60, clean_session: bool = True) -> bytes:
    flags = 0x02 if clean_session else 0x00
    var = _utf8('MQTT') + bytes([4, flags]) + struct.pack('!H', keepalive)
    payload = _utf8(client_id)
    body = var + payload
    return b'\x10' + _encode_rem_len(len(body)) + body


def build_mqtt_publish(topic: str, payload: bytes, qos: int = 0, packet_id: int = 1) -> bytes:
    hdr_byte = 0x30 | ((qos & 0x03) << 1)
    body = _utf8(topic)
    if qos > 0:
        body += struct.pack('!H', packet_id & 0xFFFF)
    body += payload
    return bytes([hdr_byte]) + _encode_rem_len(len(body)) + body


def build_mqtt_subscribe(topic_filter: str, qos: int = 0, packet_id: int = 1) -> bytes:
    body = struct.pack('!H', packet_id & 0xFFFF) + _utf8(topic_filter) + bytes([qos & 0x03])
    return b'\x82' + _encode_rem_len(len(body)) + body


def build_mqtt_pingreq() -> bytes:
    return b'\xc0\x00'


def build_mqtt_disconnect() -> bytes:
    return b'\xe0\x00'


class PureMqttClient:
    """Minimal synchronous MQTT 3.1.1 TCP client for zero-dependency testbeds."""

    def __init__(self, client_id: str, keepalive: int = 60, bind_ip: str = None):
        self.client_id = client_id
        self.keepalive = keepalive
        self.bind_ip = bind_ip
        self.sock = None
        self.pkt_id = 1

    def connect(self, host: str, port: int, timeout: float = 5.0):
        src = (self.bind_ip, 0) if self.bind_ip else None
        s = socket.create_connection((host, port), timeout=timeout, source_address=src)
        s.settimeout(timeout)
        s.sendall(build_mqtt_connect(self.client_id, keepalive=self.keepalive))
        s.recv(64)
        self.sock = s

    def publish(self, topic: str, payload: bytes, qos: int = 0):
        if self.sock is None:
            raise RuntimeError('Not connected')
        pid = self.pkt_id
        self.pkt_id = (self.pkt_id % 65000) + 1
        self.sock.sendall(build_mqtt_publish(topic, payload, qos=qos, packet_id=pid))
        if qos == 1:
            try:
                self.sock.settimeout(1.0)
                self.sock.recv(16)
            except socket.timeout:
                pass
        elif qos == 2:
            try:
                self.sock.settimeout(1.0)
                data = self.sock.recv(16)
                if len(data) >= 4 and (data[0] >> 4) == 5:
                    self.sock.sendall(b'\x62\x02' + data[2:4])  # PUBREL
                    self.sock.recv(16)
            except socket.timeout:
                pass

    def subscribe(self, topic_filter: str, qos: int = 0):
        if self.sock is None:
            raise RuntimeError('Not connected')
        pid = self.pkt_id
        self.pkt_id = (self.pkt_id % 65000) + 1
        self.sock.sendall(build_mqtt_subscribe(topic_filter, qos=qos, packet_id=pid))
        try:
            self.sock.settimeout(1.0)
            self.sock.recv(32)
        except socket.timeout:
            pass

    def ping(self):
        if self.sock is not None:
            self.sock.sendall(build_mqtt_pingreq())

    def disconnect_clean(self):
        if self.sock is not None:
            try:
                self.sock.sendall(build_mqtt_disconnect())
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


SENSOR_PROFILES = [
    ('temp_room_01', 'building/floor1/temp', 0, 2.0),
    ('humidity_room_01', 'building/floor1/humidity', 0, 3.0),
    ('power_meter_01', 'grid/panel_a/watt', 1, 1.0),
    ('pressure_pipe_01', 'plant/line1/pressure', 1, 1.5),
    ('vibration_motor_01', 'plant/line1/vibration', 0, 0.5),
    ('valve_ctrl_01', 'plant/line2/valve', 2, 5.0),
    ('water_level_01', 'tank/north/level', 1, 4.0),
    ('air_co2_01', 'building/floor2/co2', 0, 6.0),
    ('solar_inv_01', 'energy/solar/voltage', 1, 2.5),
    ('door_badge_01', 'security/lobby/badge', 2, 12.0),
    ('fridge_temp_01', 'coldchain/unit3/temp', 1, 8.0),
    ('gw_heartbeat_01', 'gateway/status/health', 0, 15.0),
]


def run_sensor_worker(
    idx: int,
    profile: tuple,
    host: str,
    port: int,
    stop_at: float,
    seed: int,
    stats: dict,
    lock: threading.Lock,
    bind_ip: str = None,
):
    name, topic, qos, base_interval = profile
    rng = random.Random(seed + idx * 101)
    cid = f't2_sensor_{name}'
    client = PureMqttClient(cid, keepalive=60, bind_ip=bind_ip)
    next_reconnect = time.time() + rng.uniform(1800, 5400)
    sent = 0
    reconnects = 0
    errors = 0

    while time.time() < stop_at:
        try:
            if client.sock is None:
                client.connect(host, port)
                if idx % 4 == 0:
                    client.subscribe('commands/' + name, qos=0)
            now = time.time()
            if now >= next_reconnect:
                client.disconnect_clean()
                reconnects += 1
                time.sleep(rng.uniform(0.3, 1.2))
                next_reconnect = time.time() + rng.uniform(1800, 5400)
                continue
            # Slight smooth diurnal jitter around base rate
            val = round(20.0 + 5.0 * math.sin(now / 600.0 + idx) + rng.uniform(-0.5, 0.5), 3)
            msg = json.dumps({'sensor': name, 'ts': round(now, 3), 'val': val}).encode('utf-8')
            client.publish(topic, msg, qos=qos)
            sent += 1
            jitter = rng.uniform(0.85, 1.15)
            time.sleep(min(max(0.05, base_interval * jitter), max(0.0, stop_at - time.time())))
        except OSError:
            errors += 1
            client.sock = None
            time.sleep(min(2.0, max(0.0, stop_at - time.time())))

    client.disconnect_clean()
    with lock:
        stats['clients'].append({
            'client_id': cid,
            'bind_ip': bind_ip,
            'topic': topic,
            'qos': qos,
            'messages_sent': sent,
            'clean_reconnects': reconnects,
            'socket_errors': errors,
        })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--broker', default='127.0.0.1', help='MQTT broker IP/hostname')
    p.add_argument('--port', type=int, default=1883)
    p.add_argument('--clients', type=int, default=12, help='Number of concurrent sensor clients (>=10 recommended)')
    p.add_argument('--hours', type=float, default=14.0, help='Capture duration in hours (default: 14.0h)')
    p.add_argument('--duration-seconds', type=float, default=None, help='Override duration in seconds (for dry-run tests)')
    p.add_argument('--bind-prefix', default=None, help='Optional IPv4 prefix (e.g. 127.0.0.) to bind client i to <prefix><11+i> as distinct actor IPs')
    p.add_argument('--seed', type=int, default=20261215)
    p.add_argument('--out', type=Path, default=Path('benign_simulator_meta.json'))
    args = p.parse_args()

    dur_s = float(args.duration_seconds) if args.duration_seconds is not None else float(args.hours) * 3600.0
    start_ts = time.time()
    stop_at = start_ts + dur_s
    stats = {'clients': []}
    lock = threading.Lock()

    profiles = [
        SENSOR_PROFILES[i % len(SENSOR_PROFILES)]
        if i < len(SENSOR_PROFILES)
        else (f'extra_sensor_{i+1:02d}', f'building/extra/s{i+1}', i % 3, 2.0 + (i % 5))
        for i in range(max(1, args.clients))
    ]
    print(f'[T2-SIM] Starting {len(profiles)} MQTT sensor clients -> {args.broker}:{args.port} for {dur_s:.1f}s ({dur_s/3600:.2f}h)', flush=True)

    threads = [
        threading.Thread(
            target=run_sensor_worker,
            args=(i, prof, args.broker, args.port, stop_at, args.seed, stats, lock,
                  f'{args.bind_prefix}{11 + i}' if args.bind_prefix else None),
            daemon=True,
        )
        for i, prof in enumerate(profiles)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    meta = {
        'broker': args.broker,
        'port': args.port,
        'clients_count': len(profiles),
        'seed': args.seed,
        'paho_available': mqtt_paho is not None,
        'start_epoch': start_ts,
        'end_epoch': time.time(),
        'total_messages': sum(c['messages_sent'] for c in stats['clients']),
        'total_reconnects': sum(c['clean_reconnects'] for c in stats['clients']),
        'clients': stats['clients'],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f"[T2-SIM] Completed: {meta['total_messages']} messages, {meta['total_reconnects']} reconnects -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
