# -*- coding: utf-8 -*-
"""Real-time Live Network IDS for Raspberry Pi 4 (V8.1 ONNX INT8, Torch-free).

Captures live packets from a network interface via `tcpdump -l -n -U -w -`
(or reads a live binary PCAP stream from stdin with `--stdin-pcap`) and feeds
them into the V8.1 SessionBuffer + EEFP INT8 pipeline with real-time deadline
polling and console alerts.

Usage on Raspberry Pi 4:
  sudo ~/datn_ids/venv_int8/bin/python3 live_ids.py --iface wlan0 --filter "not port 22"
  sudo ~/datn_ids/venv_int8/bin/python3 live_ids.py --iface any --filter "tcp port 1883 or udp" --max-buffer-seconds 5 --out ~/sdcard/live_run
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import csv
import json
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / 'runtime'
sys.path.insert(0, str(HERE))

from runtime.config_loader import load_config
from runtime.controller import build_engine
from runtime.core.onnx_backend import DEFAULT_PRECISION, VALID_PRECISIONS
from runtime.io.session_stream import SessionBuffer

try:
    import psutil
except ImportError:
    psutil = None


PCAP_MAGICS = {
    b'\xd4\xc3\xb2\xa1': ('<', 1e6),
    b'\xa1\xb2\xc3\xd4': ('>', 1e6),
    b'\x4d\x3c\xb2\xa1': ('<', 1e9),
    b'\xa1\xb2\x3c\x4d': ('>', 1e9),
}


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _rss_mb():
    if psutil is None:
        return None
    try:
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def _pcap_reader_thread(raw_stream, out_q: queue.Queue, link_holder: list, stop_ev: threading.Event):
    try:
        hdr = _read_exact(raw_stream, 24)
        if len(hdr) < 24:
            out_q.put(('EOF', None, None))
            return
        magic = hdr[:4]
        if magic not in PCAP_MAGICS:
            out_q.put(('ERR', f'Unsupported PCAP magic: {magic!r}', None))
            return
        endian, divisor = PCAP_MAGICS[magic]
        link = struct.unpack_from(endian + 'I', hdr, 20)[0]
        link_holder.append(link)
        while not stop_ev.is_set():
            ph = _read_exact(raw_stream, 16)
            if len(ph) < 16:
                break
            sec, frac, cap, _wire = struct.unpack(endian + 'IIII', ph)
            data = _read_exact(raw_stream, cap)
            if len(data) < cap:
                break
            out_q.put(('PKT', sec + frac / divisor, data))
    except Exception as exc:
        out_q.put(('ERR', str(exc), None))
    finally:
        out_q.put(('EOF', None, None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=None, help='Path to config.yaml (default: V8_1_edge_int8/config.yaml)')
    p.add_argument('--iface', default='wlan0', help='Network interface for tcpdump (e.g. eth0, wlan0, any)')
    p.add_argument('--filter', default='not port 22', help='BPF filter for tcpdump (default excludes SSH port 22)')
    p.add_argument('--stdin-pcap', action='store_true', help='Read raw binary PCAP stream from stdin instead of spawning tcpdump')
    p.add_argument('--precision', choices=list(VALID_PRECISIONS), default=None)
    p.add_argument('--ort-threads', type=int, default=None)
    p.add_argument('--max-buffer-seconds', type=float, default=5.0, help='Live flush timeout in seconds (default: 5.0s for responsive demo)')
    p.add_argument('--adaptive-flush-seconds', type=float, default=2.0, help='Early flush threshold on protocol error or session risk in sparse traffic (default: 2.0s)')
    p.add_argument('--out', type=Path, default=None, help='Optional directory to save live predictions/windows/alerts')
    p.add_argument('--quiet-normal', action='store_true', help='Only print windows that contain operational alerts')
    args = p.parse_args()

    cfg = load_config(args.config)
    rt_cfg = cfg['runtime']
    if args.precision is None:
        args.precision = str(rt_cfg.get('precision', DEFAULT_PRECISION))
    if args.ort_threads is None:
        args.ort_threads = int(rt_cfg.get('ort_threads', 1))

    os.environ['V8_PRECISION'] = args.precision
    os.environ['V8_ORT_THREADS'] = str(max(1, args.ort_threads))

    print(f'[LIVE-IDS] Loading V8.1 ({args.precision}, threads={args.ort_threads})...', flush=True)
    t_load = time.perf_counter()
    engine = build_engine(
        policy=str(rt_cfg.get('policy', 'bounded_routed')),
        adaptation=True,
        session_mode=str(rt_cfg.get('session_mode', 'guard')),
        seed=int(cfg.get('seed', 20261102)),
    )
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = True
    stream = SessionBuffer(
        engine,
        max_wait_seconds=args.max_buffer_seconds,
        session_mode='guard',
        early_session_alerts=True,
        early_probe_policy='event',
        adaptive_flush_seconds=args.adaptive_flush_seconds,
    )
    print(f'[LIVE-IDS] Engine ready in {time.perf_counter()-t_load:.2f}s (RSS={_rss_mb()} MB)', flush=True)

    handles = {}
    writer = None
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        handles['csv'] = (args.out / 'live_predictions.csv').open('w', encoding='utf-8', newline='')
        writer = csv.writer(handles['csv'])
        writer.writerow([
            'global_packet_index', 'epoch_time', 'window', 'source_attack', 'operational_attack',
            'score', 'session_id', 'protocol_status', 'scorer',
        ])
        handles['win'] = (args.out / 'live_windows.jsonl').open('w', encoding='utf-8')
        handles['alert'] = (args.out / 'live_alerts.jsonl').open('w', encoding='utf-8')

    tcpdump_proc = None
    if args.stdin_pcap:
        raw_stream = sys.stdin.buffer
        print('[LIVE-IDS] Reading binary PCAP stream from stdin...', flush=True)
    else:
        cmd = ['tcpdump', '-l', '-n', '-U', '-s', '0', '-w', '-', '-i', args.iface]
        if args.filter.strip():
            cmd.extend(args.filter.strip().split())
        print(f'[LIVE-IDS] Starting capture: {" ".join(cmd)}', flush=True)
        tcpdump_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        raw_stream = tcpdump_proc.stdout

    q = queue.Queue(maxsize=8192)
    link_holder = []
    stop_ev = threading.Event()
    reader = threading.Thread(target=_pcap_reader_thread, args=(raw_stream, q, link_holder, stop_ev), daemon=True)
    reader.start()

    def _handle_sig(_signum, _frame):
        stop_ev.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    pkt_id = 0
    total_alerts = 0
    total_ee = 0
    total_emitted = 0
    peak_rss = _rss_mb() or 0.0
    t_start = time.monotonic()
    first_pkt_ts = None

    def emit_window(event):
        nonlocal total_alerts, total_ee, total_emitted, peak_rss
        if event is None:
            return
        r = event['result']
        items = event['packets']
        n = len(items)
        atk_n = int(r['attack'].sum())
        src_n = int((r['source_attack'] == 1).sum())
        ee_n = int(r.get('early_exit_packets', 0))
        dec_n = int(r.get('decoder_forward_rows_flush', 0))
        total_alerts += atk_n
        total_ee += ee_n
        total_emitted += n
        rss = _rss_mb()
        if rss is not None:
            peak_rss = max(peak_rss, rss)

        if writer is not None:
            for j, item in enumerate(items):
                o = r['session_records'][j]
                writer.writerow([
                    item['packet_index'], item['metadata']['epoch_time'], r['window'],
                    int(r['source_attack'][j]), int(r['attack'][j]), round(float(r['score'][j]), 5),
                    o['session_id'] or '', o['status'], o['scorer'],
                ])
            handles['csv'].flush()
            handles['win'].write(json.dumps({
                k: v for k, v in r.items() if k not in ['attack', 'source_attack', 'score', 'session_records', 'eefp_exit1_normal_mask']
            }) + '\n')
            handles['win'].flush()

        if atk_n > 0 or not args.quiet_normal:
            tag = 'WARMUP' if r.get('warming_up') else ('ALERT' if atk_n > 0 else 'OK   ')
            print(
                f'[{tag}][WIN #{r["window"]:04d}] pkts={n:4d} ({r["flush_reason"]:8s}) | '
                f'alerts={atk_n:4d} (src={src_n:4d}) | EE={100*ee_n/max(1,n):5.1f}% | '
                f'dec_rows={dec_n:4d} | RSS={rss} MB',
                flush=True,
            )

    def emit_early_alerts():
        for alert in stream.drain_alerts():
            print(f'[EARLY-SESSION-ALERT] {json.dumps(alert)}', flush=True)
            if 'alert' in handles:
                handles['alert'].write(json.dumps(alert) + '\n')
                handles['alert'].flush()

    try:
        print('[LIVE-IDS] Listening... (Press Ctrl+C to stop cleanly)', flush=True)
        while not stop_ev.is_set():
            try:
                kind, a, b = q.get(timeout=0.5)
            except queue.Empty:
                now_wall = max(stream.watermark, time.monotonic() - t_start)
                emit_window(stream.poll(now_wall))
                emit_early_alerts()
                continue

            if kind == 'EOF':
                break
            if kind == 'ERR':
                print(f'[LIVE-IDS][ERROR] {a}', file=sys.stderr, flush=True)
                break

            ts, pkt = a, b
            link = link_holder[0]
            if link not in (1, 113):
                raise ValueError(f'Unsupported datalink {link}; use Ethernet (1) or Linux cooked (113)')
            if first_pkt_ts is None:
                first_pkt_ts = ts
            # Monotonic clock aligned with wall-clock deadline polling
            clock = max(stream.watermark, time.monotonic() - t_start)
            meta = dict(file_index=0, local_packet_index=pkt_id, epoch_time=float(ts))
            for ev in stream.push_packet(pkt, link, pkt_id, clock, meta):
                emit_window(ev)
            emit_early_alerts()
            pkt_id += 1
    finally:
        stop_ev.set()
        if tcpdump_proc is not None:
            tcpdump_proc.terminate()
            try:
                tcpdump_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                tcpdump_proc.kill()
        emit_window(stream.finish_input())
        emit_early_alerts()
        for h in handles.values():
            h.close()
        elapsed = max(1e-6, time.monotonic() - t_start)
        print(
            f'\n[LIVE-IDS SUMMARY] packets={pkt_id:,} | emitted={total_emitted:,} | '
            f'operational_alerts={total_alerts:,} | EE_rate={100*total_ee/max(1,total_emitted):.2f}% | '
            f'elapsed={elapsed:.2f}s | peak_rss={peak_rss:.2f} MB',
            flush=True,
        )


if __name__ == '__main__':
    main()
