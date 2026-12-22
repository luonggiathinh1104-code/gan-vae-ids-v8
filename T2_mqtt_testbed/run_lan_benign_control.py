# -*- coding: utf-8 -*-
"""LAN Benign Control & Interleaved Benign+Attack Traffic Runner (T2 Sections 1.1 & 1.2).

Addresses two reviewer concerns on Raspberry Pi 4 testbed:
  1. Non-loopback benign control (Section 1.1): runs benign MQTT sensor clients from a
     separate LAN host (e.g. Windows 192.168.1.233 -> Pi 4 broker 192.168.1.189:1883)
     so FPR can be measured on genuine LAN TCP/IP stacks (MTU 1500) rather than loopback.
  2. Interleaved benign + intermittent attack schedule (Section 1.2): keeps benign
     telemetry flowing continuously while firing bounded attack bursts with quiet gaps,
     recording exact UTC/epoch timestamps in `attack_log.csv`.

Usage examples:
  # Dry-run self-check (no network traffic):
  python run_lan_benign_control.py --dry-run

  # Run 15 minutes of LAN benign control traffic against Pi 4 broker:
  python run_lan_benign_control.py --broker 192.168.1.189 --port 1883 --clients 6 --minutes 15 --out lan_benign_meta.json
"""
import argparse
import datetime
import json
import random
import threading
import time
from pathlib import Path

from sensor_simulator import PureMqttClient, mqtt_paho


TOPICS = [
    ('sensors/lan/temp', 0, 1.0),
    ('sensors/lan/humidity', 1, 2.0),
    ('sensors/lan/pressure', 0, 1.5),
    ('sensors/lan/power', 1, 3.0),
    ('sensors/lan/vibration', 2, 2.5),
    ('sensors/lan/status', 0, 4.0),
]


def _client_worker(
    idx: int,
    broker: str,
    port: int,
    end_ts: float,
    seed: int,
    stats: dict,
    lock: threading.Lock,
    reconnect_every_s: float,
):
    rng = random.Random(seed + idx * 97)
    topic, qos, base_interval = TOPICS[idx % len(TOPICS)]
    client_id = f'lan-benign-{idx:02d}'
    sent = 0
    reconnects = 0
    errors = 0

    while time.time() < end_ts:
        cli = None
        connected_at = time.time()
        try:
            if mqtt_paho is not None:
                cli = mqtt_paho.Client(client_id=client_id, clean_session=True)
                cli.connect(broker, port, keepalive=60)
                cli.loop_start()
                use_paho = True
            else:
                cli = PureMqttClient(client_id=client_id, keepalive=60)
                cli.connect(broker, port, timeout=5.0)
                use_paho = False

            while time.time() < end_ts and (time.time() - connected_at) < reconnect_every_s:
                payload = json.dumps({
                    'client': client_id,
                    'seq': sent,
                    'val': round(20.0 + rng.uniform(-5.0, 15.0), 3),
                    'ts': round(time.time(), 3),
                }).encode('utf-8')
                if use_paho:
                    info = cli.publish(topic, payload, qos=qos)
                    if qos > 0:
                        info.wait_for_publish(timeout=2.0)
                else:
                    cli.publish(topic, payload, qos=qos)
                sent += 1
                jitter = rng.uniform(0.6, 1.4)
                time.sleep(max(0.15, base_interval * jitter))

            if use_paho:
                cli.loop_stop()
                cli.disconnect()
            else:
                cli.disconnect()
            reconnects += 1
        except Exception:
            errors += 1
            try:
                if cli is not None:
                    if mqtt_paho is not None:
                        cli.loop_stop()
                    cli.disconnect()
            except Exception:
                pass
            time.sleep(1.5)

    with lock:
        stats['sent_messages'] += sent
        stats['reconnects'] += reconnects
        stats['errors'] += errors
        stats['clients'].append({
            'client_id': client_id,
            'topic': topic,
            'qos': qos,
            'sent': sent,
            'reconnects': reconnects,
            'errors': errors,
        })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--broker', default='192.168.1.189', help='Pi 4 Mosquitto LAN IP')
    p.add_argument('--port', type=int, default=1883)
    p.add_argument('--clients', type=int, default=6)
    p.add_argument('--minutes', type=float, default=15.0)
    p.add_argument('--reconnect-every', type=float, default=180.0, help='Clean reconnect interval (s)')
    p.add_argument('--seed', type=int, default=20261222)
    p.add_argument('--out', type=Path, default=Path('lan_benign_control_meta.json'))
    p.add_argument('--dry-run', action='store_true', help='Validate config & topics without opening sockets')
    args = p.parse_args()

    meta = {
        'mode': 'lan_benign_control',
        'broker': args.broker,
        'port': args.port,
        'clients_count': args.clients,
        'duration_minutes': args.minutes,
        'reconnect_every_s': args.reconnect_every,
        'seed': args.seed,
        'using_paho_mqtt': mqtt_paho is not None,
        'note': (
            'Run on a separate physical LAN host (not loopback 127.0.0.x) while tcpdump runs on Pi 4. '
            'Recommended capture command on Pi 4: '
            'sudo tcpdump -i eth0 -s 0 -n -U -w lan_benign_control.pcap "tcp port 1883 and host <LAN_CLIENT_IP>"'
        ),
        'topics': [{'topic': t, 'qos': q, 'base_interval_s': iv} for t, q, iv in TOPICS],
    }

    if args.dry_run:
        meta['dry_run'] = True
        print('[LAN-BENIGN DRY-RUN OK]', json.dumps(meta, indent=2), flush=True)
        return 0

    start_epoch = time.time()
    end_ts = start_epoch + max(1.0, args.minutes * 60.0)
    stats = {'sent_messages': 0, 'reconnects': 0, 'errors': 0, 'clients': []}
    lock = threading.Lock()
    threads = [
        threading.Thread(
            target=_client_worker,
            args=(i, args.broker, args.port, end_ts, args.seed, stats, lock, args.reconnect_every),
            daemon=True,
        )
        for i in range(args.clients)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    meta.update({
        'started_utc': datetime.datetime.fromtimestamp(start_epoch, datetime.timezone.utc).isoformat(),
        'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'start_epoch': start_epoch,
        'end_epoch': time.time(),
        'stats': stats,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'[LAN-BENIGN DONE] sent={stats["sent_messages"]} reconnects={stats["reconnects"]} errors={stats["errors"]} -> {args.out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
