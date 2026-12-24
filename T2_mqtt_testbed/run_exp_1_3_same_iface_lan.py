# -*- coding: utf-8 -*-
"""Exp 1.3 — Same-Interface LAN Interleaved Benign + Attack Capture Orchestrator.

Runs BOTH benign MQTT sensor clients AND shuffled 8-attack bursts from the SAME
physical LAN host (e.g. Windows 192.168.1.233 -> Raspberry Pi 4 192.168.1.189:1883)
over a single physical Ethernet/Wi-Fi interface (`wlan0`, LINKTYPE_ETHERNET / EN10MB,
zero loopback `127.x.x.x` packets).

Ground-Truth Separation (Same Source IP):
  Every benign TCP client logs its OS-assigned ephemeral 5-tuple
  `(src_ip, src_port, dst_ip, dst_port, proto='TCP')` and `[connect_epoch, disconnect_epoch]`
  immediately upon connect and upon disconnect to `<out-dir>/benign_5tuples.json`.
  Because the OS kernel prevents simultaneous reuse of an active TCP 5-tuple by any
  attack socket, `eval_exp_1_3_same_iface.py` separates benign vs attack flows from the
  same LAN host with 100% ground-truth precision.

Recommended capture command on Raspberry Pi 4 (`admin@Ras4`) BEFORE starting this script:
  sudo tcpdump -i wlan0 -Z root -s 0 -n -U \\
    -w /home/admin/sdcard/exp_1_3_same_iface/exp_1_3_wlan0.pcap \\
    '(tcp port 1883 or udp) and host 192.168.1.233'
"""
import argparse
import csv
import datetime
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

from attack_runner import ALL_ATTACKS, detect_local_ip
from label_and_lock import flow_key_str
from sensor_simulator import PureMqttClient, mqtt_paho


TOPICS = [
    ('sensors/lan13/temp', 0, 0.8),
    ('sensors/lan13/humidity', 1, 1.5),
    ('sensors/lan13/pressure', 0, 1.2),
    ('sensors/lan13/power', 1, 2.0),
    ('sensors/lan13/vibration', 2, 2.2),
    ('sensors/lan13/status', 0, 3.0),
    ('sensors/lan13/co2', 1, 1.8),
    ('sensors/lan13/valve', 0, 2.5),
]


def _extract_sock_endpoint(cli, use_paho: bool):
    sock = getattr(cli, '_sock', None) if use_paho else getattr(cli, 'sock', None)
    if sock is None:
        return None
    try:
        local_ip, local_port = sock.getsockname()[:2]
        peer_ip, peer_port = sock.getpeername()[:2]
        return (str(local_ip), int(local_port), str(peer_ip), int(peer_port))
    except OSError:
        return None


def _write_benign_5tuples(path: Path, records: list, local_ip: str, broker: str, port: int, lock: threading.Lock):
    with lock:
        snapshot = list(records)
        doc = {
            'schema': 'exp_1_3_benign_5tuples_v1',
            'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'local_ip': local_ip,
            'broker_ip': broker,
            'broker_port': int(port),
            'count': len(snapshot),
            'tuples': snapshot,
        }
        tmp = path.with_suffix('.json.tmp')
        payload = json.dumps(doc, indent=2)
        for attempt in range(5):
            try:
                tmp.write_text(payload, encoding='utf-8')
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)


def _benign_worker(
    idx: int,
    broker: str,
    port: int,
    stop_event: threading.Event,
    seed: int,
    reconnect_every_s: float,
    use_paho: bool,
    tuple_records: list,
    stats: dict,
    lock: threading.Lock,
    tuples_path: Path,
):
    rng = random.Random(seed + idx * 131)
    topic, qos, base_interval = TOPICS[idx % len(TOPICS)]
    client_id = f'exp13-lan-benign-{idx:02d}'
    sent = 0
    reconnects = 0
    errors = 0

    while not stop_event.is_set():
        cli = None
        active_rec = None
        connected_at = time.time()
        try:
            if use_paho and mqtt_paho is not None:
                cli = mqtt_paho.Client(client_id=client_id, clean_session=True)
                cli.connect(broker, port, keepalive=60)
                cli.loop_start()
                actually_paho = True
            else:
                cli = PureMqttClient(client_id=client_id, keepalive=60)
                cli.connect(broker, port, timeout=5.0)
                actually_paho = False

            ep = _extract_sock_endpoint(cli, actually_paho)
            if ep is not None:
                sip, sp, dip, dp = ep
                if sip.startswith('127.') or sip == '::1':
                    raise RuntimeError(f'Refusing loopback source IP in Exp 1.3: {sip}')
                fkey = flow_key_str(('TCP', sip, sp, dip, dp))
                active_rec = {
                    'client_id': client_id,
                    'proto': 'TCP',
                    'src_ip': sip,
                    'src_port': sp,
                    'dst_ip': dip,
                    'dst_port': dp,
                    'flow_key': fkey,
                    'connect_epoch': round(connected_at, 6),
                    'disconnect_epoch': None,
                }
                with lock:
                    tuple_records.append(active_rec)
                _write_benign_5tuples(tuples_path, tuple_records, sip, broker, port, lock)

            while (not stop_event.is_set()) and ((time.time() - connected_at) < reconnect_every_s):
                payload = json.dumps({
                    'client': client_id,
                    'seq': sent,
                    'val': round(22.0 + rng.uniform(-6.0, 14.0), 3),
                    'ts': round(time.time(), 3),
                }).encode('utf-8')
                if actually_paho:
                    info = cli.publish(topic, payload, qos=qos)
                    if qos > 0:
                        info.wait_for_publish(timeout=2.0)
                else:
                    cli.publish(topic, payload, qos=qos)
                sent += 1
                jitter = rng.uniform(0.6, 1.4)
                stop_event.wait(max(0.15, base_interval * jitter))

            if actually_paho:
                cli.loop_stop()
                cli.disconnect()
            else:
                cli.disconnect()
            reconnects += 1
        except Exception as exc:
            errors += 1
            if 'loopback' in str(exc).lower():
                raise
            try:
                if cli is not None:
                    if use_paho and mqtt_paho is not None:
                        cli.loop_stop()
                    cli.disconnect()
            except Exception:
                pass
            stop_event.wait(1.0)
        finally:
            if active_rec is not None and active_rec['disconnect_epoch'] is None:
                with lock:
                    active_rec['disconnect_epoch'] = round(time.time(), 6)
                _write_benign_5tuples(tuples_path, tuple_records, active_rec['src_ip'], broker, port, lock)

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
    p.add_argument('--attacker-ip', default=None, help='Explicit local LAN IP (auto-detected if omitted)')
    p.add_argument('--clients', type=int, default=16, help='Concurrent LAN benign MQTT clients')
    p.add_argument('--warmup-benign-seconds', type=float, default=180.0, help='Benign-only warm-up before attacks')
    p.add_argument('--cooldown-benign-seconds', type=float, default=120.0, help='Benign-only cooldown after attacks')
    p.add_argument('--attack-duration', type=float, default=15.0, help='Duration per attack burst (s)')
    p.add_argument('--gap-seconds', type=float, default=60.0, help='Benign gap between attack bursts (s)')
    p.add_argument('--reconnect-every', type=float, default=180.0, help='Clean benign client reconnect interval (s)')
    p.add_argument('--attacks', nargs='+', choices=ALL_ATTACKS, default=list(ALL_ATTACKS))
    p.add_argument('--no-shuffle', action='store_true', help='Keep attack order as provided')
    p.add_argument('--use-paho', action='store_true', help='Use paho-mqtt instead of deterministic PureMqttClient')
    p.add_argument('--seed', type=int, default=20261224)
    p.add_argument('--out-dir', type=Path, default=Path('exp_1_3_same_iface_run'))
    p.add_argument('--dry-run', action='store_true', help='Validate schedule and emit dry-run artifacts with no traffic')
    args = p.parse_args()

    local_ip = args.attacker_ip or detect_local_ip(args.broker, args.port)
    if (not args.dry_run) and (local_ip.startswith('127.') or local_ip == '::1'):
        raise SystemExit(f'Refusing loopback IP {local_ip} for Exp 1.3 same-interface LAN capture!')

    rng = random.Random(args.seed)
    attack_order = list(args.attacks)
    if not args.no_shuffle:
        rng.shuffle(attack_order)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tuples_path = args.out_dir / 'benign_5tuples.json'
    atk_csv = args.out_dir / 'attack_log.csv'
    atk_json = args.out_dir / 'attack_log.json'
    meta_path = args.out_dir / 'exp_1_3_run_meta.json'

    capture_cmd = (
        f"sudo tcpdump -i wlan0 -Z root -s 0 -n -U "
        f"-w /home/admin/sdcard/exp_1_3_same_iface/exp_1_3_wlan0.pcap "
        f"'(tcp port {args.port} or udp) and host {local_ip}'"
    )

    if args.dry_run:
        now = time.time()
        dry_tuples = [
            {
                'client_id': f'exp13-lan-benign-{i:02d}',
                'proto': 'TCP',
                'src_ip': local_ip,
                'src_port': 51000 + i,
                'dst_ip': args.broker,
                'dst_port': args.port,
                'flow_key': flow_key_str(('TCP', local_ip, 51000 + i, args.broker, args.port)),
                'connect_epoch': round(now, 6),
                'disconnect_epoch': round(now + args.warmup_benign_seconds + args.cooldown_benign_seconds, 6),
            }
            for i in range(min(args.clients, 2))
        ]
        _write_benign_5tuples(tuples_path, dry_tuples, local_ip, args.broker, args.port, threading.Lock())
        atk_cmd = [
            sys.executable, str(Path(__file__).resolve().parent / 'attack_runner.py'),
            '--broker', args.broker,
            '--port', str(args.port),
            '--attacker-ip', local_ip,
            '--duration', str(args.attack_duration),
            '--gap-seconds', str(args.gap_seconds),
            '--attacks', *attack_order,
            '--dry-run',
            '--out-dir', str(args.out_dir),
        ]
        subprocess.check_call(atk_cmd)
        meta = {
            'schema': 'exp_1_3_run_meta_v1',
            'dry_run': True,
            'broker': args.broker,
            'port': args.port,
            'same_lan_ip': local_ip,
            'clients_count': args.clients,
            'warmup_benign_seconds': args.warmup_benign_seconds,
            'cooldown_benign_seconds': args.cooldown_benign_seconds,
            'attack_duration': args.attack_duration,
            'gap_seconds': args.gap_seconds,
            'attack_order': attack_order,
            'seed': args.seed,
            'use_paho': bool(args.use_paho and mqtt_paho is not None),
            'recommended_rpi4_tcpdump': capture_cmd,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        print(f'[EXP 1.3 DRY-RUN OK] order={attack_order} -> {args.out_dir}', flush=True)
        return 0

    start_epoch = time.time()
    stop_event = threading.Event()
    tuple_records = []
    stats = {'sent_messages': 0, 'reconnects': 0, 'errors': 0, 'clients': []}
    lock = threading.Lock()

    print(
        f'[EXP 1.3] Same-LAN host={local_ip} -> Broker {args.broker}:{args.port} | '
        f'{args.clients} benign clients | warmup={args.warmup_benign_seconds}s | '
        f'8 attacks x {args.attack_duration}s (gap {args.gap_seconds}s) | '
        f'cooldown={args.cooldown_benign_seconds}s',
        flush=True,
    )
    print(f'[EXP 1.3] Shuffled attack order: {attack_order}', flush=True)

    threads = [
        threading.Thread(
            target=_benign_worker,
            args=(
                i, args.broker, args.port, stop_event, args.seed,
                args.reconnect_every, args.use_paho, tuple_records, stats, lock, tuples_path,
            ),
            daemon=True,
        )
        for i in range(args.clients)
    ]
    for th in threads:
        th.start()

    print(f'[EXP 1.3] Phase 1: benign-only warm-up ({args.warmup_benign_seconds:.1f}s)...', flush=True)
    time.sleep(max(0.0, args.warmup_benign_seconds))

    print('[EXP 1.3] Phase 2: interleaved shuffled attacks (benign clients still active)...', flush=True)
    atk_cmd = [
        sys.executable, str(Path(__file__).resolve().parent / 'attack_runner.py'),
        '--broker', args.broker,
        '--port', str(args.port),
        '--attacker-ip', local_ip,
        '--duration', str(args.attack_duration),
        '--gap-seconds', str(args.gap_seconds),
        '--attacks', *attack_order,
        '--out-dir', str(args.out_dir),
    ]
    atk_start_epoch = time.time()
    subprocess.check_call(atk_cmd)
    atk_end_epoch = time.time()

    print(f'[EXP 1.3] Phase 3: benign-only cooldown ({args.cooldown_benign_seconds:.1f}s)...', flush=True)
    time.sleep(max(0.0, args.cooldown_benign_seconds))

    stop_event.set()
    for th in threads:
        th.join(timeout=10.0)
    end_epoch = time.time()
    _write_benign_5tuples(tuples_path, tuple_records, local_ip, args.broker, args.port, lock)

    if not atk_csv.is_file() or not atk_json.is_file():
        raise RuntimeError(f'attack_runner.py did not produce expected logs in {args.out_dir}')

    meta = {
        'schema': 'exp_1_3_run_meta_v1',
        'dry_run': False,
        'started_utc': datetime.datetime.fromtimestamp(start_epoch, datetime.timezone.utc).isoformat(),
        'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'start_epoch': round(start_epoch, 6),
        'attack_phase_start_epoch': round(atk_start_epoch, 6),
        'attack_phase_end_epoch': round(atk_end_epoch, 6),
        'end_epoch': round(end_epoch, 6),
        'broker': args.broker,
        'port': args.port,
        'same_lan_ip': local_ip,
        'clients_count': args.clients,
        'warmup_benign_seconds': args.warmup_benign_seconds,
        'cooldown_benign_seconds': args.cooldown_benign_seconds,
        'attack_duration': args.attack_duration,
        'gap_seconds': args.gap_seconds,
        'attack_order': attack_order,
        'seed': args.seed,
        'use_paho': bool(args.use_paho and mqtt_paho is not None),
        'benign_5tuples_logged': len(tuple_records),
        'stats': stats,
        'recommended_rpi4_tcpdump': capture_cmd,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(
        f'[EXP 1.3 DONE] benign_5tuples={len(tuple_records)} | sent_msgs={stats["sent_messages"]} '
        f'| errors={stats["errors"]} -> {args.out_dir}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
