# -*- coding: utf-8 -*-
"""Phase 2 (RPi4) — Live Network Capture Evaluation with Auditable Drop Telemetry.

Captures live packets via `tcpdump -l -n -U -s 0 -w - -i <iface> <filter>`
(or reads a raw binary PCAP stream from stdin via `--stdin-pcap`) concurrently
with a running Mosquitto broker, feeds them through the exact `runtime/run.py`
V8.5.2+T3 / V8.5.3 SessionBuffer + ConformalEEFP pipeline, and logs auditable
packet-drop counters from BOTH the Linux kernel (`tcpdump` stderr) and the
in-process Python queue (`queue_dropped_packets`).

Outputs inside --out:
  - LIVE_CAPTURE_REPORT.json
  - LIVE_CAPTURE_REPORT.md
  - live_windows.jsonl
  - live_alerts.jsonl
  - live_predictions.csv
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import csv
import datetime
import json
import queue
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from runtime.config_loader import load_config
from runtime.controller import build_engine
from runtime.core.onnx_backend import VALID_PRECISIONS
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


def parse_tcpdump_stderr(text: str) -> dict:
    """Parse tcpdump's final stderr statistics block deterministically."""
    def _match_int(pattern: str):
        m = re.search(pattern, text or '', flags=re.IGNORECASE)
        return int(m.group(1)) if m else None

    captured = _match_int(r'(\d+)\s+packets?\s+captured')
    recv_filter = _match_int(r'(\d+)\s+packets?\s+received\s+by\s+filter')
    drop_kernel = _match_int(r'(\d+)\s+packets?\s+dropped\s+by\s+kernel')
    drop_iface = _match_int(r'(\d+)\s+packets?\s+dropped\s+by\s+interface')
    tail_lines = [ln for ln in (text or '').splitlines() if ln.strip()][-12:]
    return {
        'packets_captured': captured,
        'packets_received_by_filter': recv_filter,
        'packets_dropped_by_kernel': drop_kernel,
        'packets_dropped_by_interface': drop_iface,
        'raw_stderr_tail': tail_lines,
    }


def _read_rpi4_telemetry() -> dict:
    vcg = shutil.which('vcgencmd')
    temp_c = None
    throttled = None
    if vcg:
        try:
            out_t = subprocess.check_output([vcg, 'measure_temp'], text=True, stderr=subprocess.DEVNULL).strip()
            m = re.search(r'temp=([0-9]+(?:\.[0-9]+)?)', out_t)
            if m:
                temp_c = float(m.group(1))
        except Exception:
            pass
        try:
            out_th = subprocess.check_output([vcg, 'get_throttled'], text=True, stderr=subprocess.DEVNULL).strip()
            if '=' in out_th:
                throttled = out_th.split('=', 1)[1].strip()
        except Exception:
            pass
    return {'temp_c': temp_c, 'throttled': throttled}


def _mosquitto_telemetry() -> dict:
    if psutil is None:
        return {'available': False, 'reason': 'psutil_not_installed'}
    matches = []
    for proc in psutil.process_iter(['pid', 'name', 'status', 'memory_info']):
        try:
            nm = (proc.info.get('name') or '').lower()
            if 'mosquitto' in nm:
                mi = proc.info.get('memory_info')
                matches.append({
                    'pid': int(proc.info['pid']),
                    'name': proc.info.get('name'),
                    'status': proc.info.get('status'),
                    'rss_mb': round(mi.rss / (1024.0 * 1024.0), 2) if mi else None,
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {'available': True, 'running': len(matches) > 0, 'processes': matches}


def _rss_mb():
    if psutil is None:
        return 0.0
    try:
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _pcap_reader_thread(raw_stream, out_q: queue.Queue, link_holder: list, stats: dict, stop_ev: threading.Event, t_start: float):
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
            stats['reader_packets'] += 1
            # Count true pre-queue arrival rate (includes packets dropped on queue.Full)
            stats['reader_per_sec_ts'][int(sec)] += 1
            stats['reader_per_sec_wall'][int(max(0.0, time.monotonic() - t_start))] += 1
            try:
                out_q.put_nowait(('PKT', sec + frac / divisor, data))
                qsz = out_q.qsize()
                if qsz > stats['max_queue_depth']:
                    stats['max_queue_depth'] = qsz
            except queue.Full:
                # Explicitly count dropped packets rather than blocking tcpdump or dropping silently
                stats['queue_dropped_packets'] += 1
    except Exception as exc:
        if not stop_ev.is_set():
            try:
                out_q.put_nowait(('ERR', str(exc), None))
            except queue.Full:
                pass
    finally:
        try:
            out_q.put(('EOF', None, None), timeout=2.0)
        except queue.Full:
            pass


def _stderr_drain_thread(stderr_stream, chunks: list):
    try:
        for line in iter(stderr_stream.readline, b''):
            chunks.append(line.decode('utf-8', errors='replace'))
    except Exception:
        pass


def _render_markdown(report: dict) -> str:
    td = report['tcpdump_stats']
    rar = report.get('reader_arrival_rates')
    ppr = report.get('processed_pkt_ts_rates')
    dqr = report.get('dequeue_rates') or report.get('arrival_rates') or {}
    mosq = report['mosquitto_before']
    mosq_s = (
        f'running (pid={mosq["processes"][0]["pid"]}, RSS={mosq["processes"][0]["rss_mb"]} MB)'
        if mosq.get('running') else 'not detected'
    )
    mode_str = 'stdin-pcap' if report['stdin_pcap'] else f'iface={report["iface"]} filter={report["filter"]}'
    qdrop_pct = report.get('queue_drop_pct', 100.0 * report['queue_dropped_packets'] / max(1, report['reader_packets']))
    dq_peak = dqr.get('peak_dequeue_rate_1s', dqr.get('peak_1s_pkt_s', 0))
    lines = [
        '# Báo cáo Phase 2 — Đánh giá Chạy Trực tiếp (`live capture`) trên Raspberry Pi 4',
        '',
        f'- **Thời điểm:** `{report["started_at_utc"]}` → `{report["finished_at_utc"]}` (`{report["elapsed_seconds"]:.2f}s`)',
        f'- **Chế độ:** `{mode_str}`',
        f'- **Cấu hình:** `{report["precision"]}`, `ort_threads={report["ort_threads"]}`, `conformal_eefp={report["conformal_eefp"]}`, `at_v2={report["at_v2"]}`, `window={report["max_packets"]}/{report["max_buffer_seconds"]}s`',
        f'- **Mosquitto broker:** `{mosq_s}`',
        f'- **Telemetry Pi 4:** temp `{report["telemetry_before"].get("temp_c")}°C` → `{report["telemetry_after"].get("temp_c")}°C`, throttled `{report["telemetry_after"].get("throttled")}`',
        '',
        '## 1. Thống kê Gói & Kiểm toán Rơi Gói (Drop Telemetry)',
        '',
        '| Chỉ tiêu | Giá trị |',
        '|---|---:|',
        f'| Gói đọc từ PCAP/tcpdump (`reader_packets`) | {report["reader_packets"]:,} |',
        f'| Gói đưa vào IDS (`packets_ingested`) | {report["packets_ingested"]:,} |',
        f'| Gói xuất quyết định (`packets_emitted`) | {report["packets_emitted"]:,} |',
        f'| Gói rơi tại hàng đợi Python (`queue_dropped_packets`) | **{report["queue_dropped_packets"]:,} ({qdrop_pct:.2f}%)** |',
        f'| Gói rơi tại kernel (`tcpdump dropped by kernel`) | **{td.get("packets_dropped_by_kernel")}** |',
        f'| Gói rơi tại interface (`dropped by interface`) | {td.get("packets_dropped_by_interface")} |',
        f'| Độ sâu hàng đợi tối đa (`max_queue_depth` / `{report["queue_size"]}`) | {report["max_queue_depth"]:,} |',
        '',
        '## 2. Lưu lượng & Phản ứng IDS',
        '',
        '| Chỉ tiêu | Giá trị |',
        '|---|---:|',
        f'| Tốc độ lấy gói khỏi hàng đợi (`dequeue_rates`, mean / p95 / `peak_dequeue_rate_1s`) | {dqr.get("mean_pkt_s", 0):.1f} / {dqr.get("p95_1s_pkt_s", 0):.1f} / **{dq_peak:,}** |',
    ]
    if rar:
        lines.append(
            f'| Tốc độ đến thực trước hàng đợi (`reader_arrival_rates`, ts peak / wall peak) | **{rar["pkt_ts_peak_1s"]:,}** / **{rar["wall_peak_1s"]:,}** pkt/s |'
        )
    if ppr:
        lines.append(
            f'| Đỉnh 1s theo timestamp gói đã xử lý (`processed_pkt_ts_rates`, cận dưới) | **{ppr["peak_1s_pkt_s"]:,}** pkt/s |'
        )
    lines.extend([
        f'| Số cửa sổ đã flush | {report["windows_flushed"]:,} |',
        f'| Tổng cảnh báo vận hành (`operational_alerts`) | {report["operational_alerts"]:,} |',
        f'| Tỷ lệ thoát sớm (`EE%`) | {report["early_exit_rate"]*100:.2f}% |',
        f'| Cập nhật AT / Rollback | {report["reference_updates"]} / {report["rollbacks"]} |',
        f'| Peak RSS (MB) | {report["peak_rss_mb"]:.2f} |',
        '',
    ])
    rwl = report.get('real_wall_clock_latency_s')
    if rwl and rwl.get('all_packets'):
        ap_l = rwl['all_packets']
        al_l = rwl.get('alert_packets')
        lines.extend([
            '## 2b. Độ trễ đầu cuối theo đồng hồ tường thực (`emitted_wall_epoch − packet_epoch`)',
            '',
            '| Tập gói | Số lượng | p50 (s) | p95 (s) | p99 (s) | max (s) |',
            '|---|---:|---:|---:|---:|---:|',
            f'| Mọi gói | {ap_l["count"]:,} | {ap_l["p50_s"]:.4f} | {ap_l["p95_s"]:.4f} | {ap_l["p99_s"]:.4f} | {ap_l["max_s"]:.4f} |',
        ])
        if al_l and al_l.get('count', 0) > 0:
            lines.append(f'| Gói cảnh báo (`operational_attack=1`) | {al_l["count"]:,} | {al_l["p50_s"]:.4f} | {al_l["p95_s"]:.4f} | {al_l["p99_s"]:.4f} | {al_l["max_s"]:.4f} |')
        lines.append('')
    if td.get('raw_stderr_tail'):
        lines.extend(['## 3. Log `tcpdump` stderr', '', '```text', *td['raw_stderr_tail'], '```', ''])
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=None)
    ap.add_argument('--iface', default='wlan0')
    ap.add_argument('--filter', default='tcp port 1883 or udp')
    ap.add_argument('--stdin-pcap', action='store_true')
    ap.add_argument('--duration', type=float, default=180.0, help='Seconds to capture (0 = until Ctrl+C / EOF)')
    ap.add_argument('--precision', choices=list(VALID_PRECISIONS), default='fp32')
    ap.add_argument('--ort-threads', type=int, default=1)
    ap.add_argument('--no-conformal-eefp', action='store_true')
    ap.add_argument('--eefp-model', type=Path, default=None)
    ap.add_argument('--legacy-attack-rules', action='store_true')
    ap.add_argument('--no-adaptive-behavior', action='store_true')
    ap.add_argument('--no-at-v2', action='store_true')
    ap.add_argument('--max-packets', type=int, default=512)
    ap.add_argument('--max-buffer-seconds', type=float, default=10.0)
    ap.add_argument('--adaptive-flush-seconds', type=float, default=2.0)
    ap.add_argument('--queue-size', type=int, default=32768)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--quiet-normal', action='store_true')
    args = ap.parse_args()

    conformal_eefp = not args.no_conformal_eefp
    adaptive_behavior = not args.no_adaptive_behavior
    at_v2 = not args.no_at_v2
    pure_ai_mode = not bool(args.legacy_attack_rules)
    strict_pure_ai_mode = pure_ai_mode

    os.environ['V8_PRECISION'] = args.precision
    os.environ['V8_ORT_THREADS'] = str(max(1, int(args.ort_threads)))

    cfg = load_config(args.config)
    rt_cfg = cfg['runtime']
    seed = int(cfg.get('seed', 20261102))
    np.random.seed(seed)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tel_before = _read_rpi4_telemetry()
    mosq_before = _mosquitto_telemetry()

    print(
        f'[LIVE-EVAL] Loading engine (precision={args.precision}, threads={args.ort_threads}, '
        f'conformal={conformal_eefp}, at_v2={at_v2}, window={args.max_packets}/{args.max_buffer_seconds}s)...',
        flush=True,
    )
    t_load = time.perf_counter()
    engine = build_engine(
        policy=str(rt_cfg.get('policy', 'bounded_routed')),
        adaptation=True,
        session_mode=str(rt_cfg.get('session_mode', 'guard')),
        seed=seed,
    )
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = True
    eefp_artifact_path_str = None
    eefp_artifact_version_str = None
    eefp_artifact_sha256_str = None
    if hasattr(engine, 'eefp_enabled'):
        engine.eefp_enabled = True
        engine.eefp_exit2_enabled = True
        if conformal_eefp:
            engine.conformal_eefp = True
            from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
            import hashlib
            if args.eefp_model is not None:
                conf_path = args.eefp_model
            elif args.legacy_attack_rules:
                conf_path = EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_conformal.pkl'
            else:
                conf_path = EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai' / 'eefp_conformal_strict_pure_ai.pkl'
            if not conf_path.is_file():
                raise FileNotFoundError(f'Missing required Conformal EEFP artifact (no silent fallback): {conf_path}')
            engine.eefp = ConformalEEFPPredictor(conf_path)
            eefp_artifact_path_str = str(conf_path.resolve())
            eefp_artifact_version_str = str(getattr(engine.eefp, 'artifact_version', 'unknown'))
            eefp_artifact_sha256_str = hashlib.sha256(conf_path.read_bytes()).hexdigest()
        else:
            from runtime.early_exit.eefp_predictor import EEFPPredictor
            model_path = EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_model.pkl'
            if model_path.is_file():
                engine.eefp = EEFPPredictor(model_path)

    stream = SessionBuffer(
        engine,
        max_packets=int(args.max_packets),
        max_wait_seconds=float(args.max_buffer_seconds),
        session_mode=str(rt_cfg.get('session_mode', 'guard')),
        early_session_alerts=True,
        early_probe_policy='event',
        adaptive_flush_seconds=float(args.adaptive_flush_seconds),
        adaptive_behavior=adaptive_behavior,
        at_v2=at_v2,
        pure_ai=pure_ai_mode,
        strict_pure_ai=strict_pure_ai_mode,
    )
    print(f'[LIVE-EVAL] Ready in {time.perf_counter()-t_load:.2f}s (RSS={_rss_mb():.2f} MB)', flush=True)

    f_csv = (out_dir / 'live_predictions.csv').open('w', encoding='utf-8', newline='')
    writer = csv.writer(f_csv)
    writer.writerow([
        'global_packet_index', 'epoch_time', 'emitted_wall_epoch', 'window', 'source_attack', 'operational_attack',
        'score', 'session_id', 'protocol_status', 'scorer',
    ])
    f_win = (out_dir / 'live_windows.jsonl').open('w', encoding='utf-8')
    f_alert = (out_dir / 'live_alerts.jsonl').open('w', encoding='utf-8')

    tcpdump_proc = None
    stderr_chunks = []
    stderr_thread = None
    if args.stdin_pcap:
        raw_stream = sys.stdin.buffer
        print('[LIVE-EVAL] Reading binary PCAP stream from stdin...', flush=True)
    else:
        cmd = ['tcpdump', '-l', '-n', '-U', '-s', '0', '-w', '-', '-i', args.iface]
        if args.filter.strip():
            cmd.extend(args.filter.strip().split())
        print(f'[LIVE-EVAL] Starting capture: {" ".join(cmd)}', flush=True)
        tcpdump_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        raw_stream = tcpdump_proc.stdout
        stderr_thread = threading.Thread(target=_stderr_drain_thread, args=(tcpdump_proc.stderr, stderr_chunks), daemon=True)
        stderr_thread.start()

    q = queue.Queue(maxsize=max(256, int(args.queue_size)))
    link_holder = []
    reader_stats = {
        'reader_packets': 0,
        'queue_dropped_packets': 0,
        'max_queue_depth': 0,
        'reader_per_sec_ts': defaultdict(int),
        'reader_per_sec_wall': defaultdict(int),
    }
    stop_ev = threading.Event()
    t_start = time.monotonic()
    reader = threading.Thread(
        target=_pcap_reader_thread,
        args=(raw_stream, q, link_holder, reader_stats, stop_ev, t_start),
        daemon=True,
    )
    reader.start()

    def _handle_sig(_signum, _frame):
        stop_ev.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    pkt_id = 0
    total_alerts = 0
    total_ee = 0
    total_emitted = 0
    windows_flushed = 0
    ref_updates = 0
    rollbacks = 0
    peak_rss = _rss_mb()
    per_sec_counts = defaultdict(int)
    processed_pkt_ts_counts = defaultdict(int)
    wall_lat_all = []
    wall_lat_alerts = []

    def emit_window(event):
        nonlocal total_alerts, total_ee, total_emitted, windows_flushed, ref_updates, rollbacks, peak_rss
        if event is None:
            return
        emit_wall_epoch = time.time()
        r = event['result']
        items = event['packets']
        n = len(items)
        atk_n = int(r['attack'].sum())
        src_n = int((r['source_attack'] == 1).sum())
        ee_n = int(r.get('early_exit_packets', 0))
        total_alerts += atk_n
        total_ee += ee_n
        total_emitted += n
        windows_flushed += 1
        ref_updates += int(r.get('reference_refreshed', False))
        rollbacks += int(r.get('rollback', False))
        rss = _rss_mb()
        if rss > peak_rss:
            peak_rss = rss

        for j, item in enumerate(items):
            o = r['session_records'][j]
            pkt_ep = float(item['metadata']['epoch_time'])
            atk_bit = int(r['attack'][j])
            if not args.stdin_pcap:
                dt_wall = max(0.0, emit_wall_epoch - pkt_ep)
                wall_lat_all.append(dt_wall)
                if atk_bit == 1:
                    wall_lat_alerts.append(dt_wall)
            writer.writerow([
                item['packet_index'], pkt_ep, round(emit_wall_epoch, 6), r['window'],
                int(r['source_attack'][j]), atk_bit, round(float(r['score'][j]), 5),
                o['session_id'] or '', o['status'], o['scorer'],
            ])
        f_win.write(json.dumps({
            k: v for k, v in r.items()
            if k not in ('attack', 'source_attack', 'score', 'session_records', 'eefp_exit1_normal_mask')
        }) + '\n')

        if atk_n > 0 or not args.quiet_normal:
            tag = 'WARMUP' if r.get('warming_up') else ('ALERT' if atk_n > 0 else 'OK   ')
            print(
                f'[{tag}][W#{r["window"]:04d}] pkts={n:4d} ({r["flush_reason"]:8s}) | '
                f'alerts={atk_n:4d} (src={src_n:4d}) | EE={100*ee_n/max(1,n):5.1f}% | '
                f'qdrop={reader_stats["queue_dropped_packets"]} | RSS={rss:.1f}MB',
                flush=True,
            )

    def emit_early_alerts():
        for alert in stream.drain_alerts():
            f_alert.write(json.dumps(alert) + '\n')

    try:
        while not stop_ev.is_set():
            now_elapsed = time.monotonic() - t_start
            if args.duration > 0 and now_elapsed >= args.duration:
                print(f'[LIVE-EVAL] Reached duration={args.duration:.1f}s — stopping cleanly...', flush=True)
                break
            try:
                kind, a, b = q.get(timeout=0.25)
            except queue.Empty:
                now_wall = max(stream.watermark, time.monotonic() - t_start)
                emit_window(stream.poll(now_wall))
                emit_early_alerts()
                continue

            if kind == 'EOF':
                break
            if kind == 'ERR':
                print(f'[LIVE-EVAL][ERROR] {a}', file=sys.stderr, flush=True)
                break

            ts, pkt = a, b
            link = link_holder[0]
            if link not in (1, 113):
                raise ValueError(f'Unsupported datalink {link}; use Ethernet (1) or Linux cooked (113)')
            sec_bucket = int(max(0.0, time.monotonic() - t_start))
            per_sec_counts[sec_bucket] += 1
            processed_pkt_ts_counts[int(ts)] += 1
            clock = max(stream.watermark, time.monotonic() - t_start)
            meta = dict(file_index=0, local_packet_index=pkt_id, epoch_time=float(ts))
            for ev in stream.push_packet(pkt, link, pkt_id, clock, meta):
                emit_window(ev)
            emit_early_alerts()
            pkt_id += 1
    finally:
        stop_ev.set()
        if tcpdump_proc is not None:
            # Send SIGINT on POSIX so tcpdump flushes and prints exact kernel drop summary
            try:
                sig = signal.SIGINT if hasattr(signal, 'SIGINT') and sys.platform != 'win32' else signal.SIGTERM
                tcpdump_proc.send_signal(sig)
            except Exception:
                tcpdump_proc.terminate()
            try:
                tcpdump_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                tcpdump_proc.kill()
                tcpdump_proc.wait(timeout=2.0)
        reader.join(timeout=2.0)
        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)

        # Drain any remaining queued packets
        while True:
            try:
                kind, a, b = q.get_nowait()
            except queue.Empty:
                break
            if kind != 'PKT':
                continue
            ts, pkt = a, b
            link = link_holder[0]
            sec_bucket = int(max(0.0, time.monotonic() - t_start))
            per_sec_counts[sec_bucket] += 1
            processed_pkt_ts_counts[int(ts)] += 1
            clock = max(stream.watermark, time.monotonic() - t_start)
            meta = dict(file_index=0, local_packet_index=pkt_id, epoch_time=float(ts))
            for ev in stream.push_packet(pkt, link, pkt_id, clock, meta):
                emit_window(ev)
            pkt_id += 1

        emit_window(stream.finish_input())
        emit_early_alerts()
        f_csv.close()
        f_win.close()
        f_alert.close()

    elapsed_s = max(1e-6, time.monotonic() - t_start)
    finished_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tel_after = _read_rpi4_telemetry()
    mosq_after = _mosquitto_telemetry()
    td_stats = parse_tcpdump_stderr(''.join(stderr_chunks))

    if per_sec_counts:
        vals = np.array(list(per_sec_counts.values()), dtype=np.float64)
        dequeue_rates = {
            'definition': 'Consumer dequeue rate per monotonic wall-clock second (NOT true pre-queue arrival rate).',
            'active_seconds': int(len(vals)),
            'mean_pkt_s': round(float(pkt_id / elapsed_s), 2),
            'mean_active_pkt_s': round(float(vals.mean()), 2),
            'p95_1s_pkt_s': round(float(np.percentile(vals, 95)), 2),
            'peak_dequeue_rate_1s': int(vals.max()),
        }
    else:
        dequeue_rates = {
            'definition': 'Consumer dequeue rate per monotonic wall-clock second (NOT true pre-queue arrival rate).',
            'active_seconds': 0, 'mean_pkt_s': 0.0, 'mean_active_pkt_s': 0.0, 'p95_1s_pkt_s': 0.0, 'peak_dequeue_rate_1s': 0,
        }

    rts = reader_stats['reader_per_sec_ts']
    rwall = reader_stats['reader_per_sec_wall']
    if rts:
        rts_vals = np.array(list(rts.values()), dtype=np.float64)
        rw_vals = np.array(list(rwall.values()), dtype=np.float64) if rwall else np.array([0.0])
        reader_arrival_rates = {
            'definition': 'True pre-queue arrival rate counted in pcap reader thread BEFORE queue.put_nowait (includes dropped packets).',
            'active_seconds': int(len(rts_vals)),
            'mean_pkt_s': round(float(reader_stats['reader_packets'] / elapsed_s), 2),
            'p95_1s_pkt_s': round(float(np.percentile(rts_vals, 95)), 2),
            'pkt_ts_peak_1s': int(rts_vals.max()),
            'wall_peak_1s': int(rw_vals.max()),
        }
    else:
        reader_arrival_rates = {
            'definition': 'True pre-queue arrival rate counted in pcap reader thread BEFORE queue.put_nowait (includes dropped packets).',
            'active_seconds': 0, 'mean_pkt_s': 0.0, 'p95_1s_pkt_s': 0.0, 'pkt_ts_peak_1s': 0, 'wall_peak_1s': 0,
        }

    if processed_pkt_ts_counts:
        pts_vals = np.array(list(processed_pkt_ts_counts.values()), dtype=np.float64)
        processed_pkt_ts_rates = {
            'definition': 'Packets/s by original PCAP epoch_time across processed packets only (lower bound excluding queue drops).',
            'active_seconds': int(len(pts_vals)),
            'p95_1s_pkt_s': round(float(np.percentile(pts_vals, 95)), 2),
            'peak_1s_pkt_s': int(pts_vals.max()),
        }
    else:
        processed_pkt_ts_rates = {
            'definition': 'Packets/s by original PCAP epoch_time across processed packets only (lower bound excluding queue drops).',
            'active_seconds': 0, 'p95_1s_pkt_s': 0.0, 'peak_1s_pkt_s': 0,
        }

    # Check engine reference stats if tracked
    tr_updates = ref_updates
    tr_rollbacks = rollbacks
    if hasattr(engine, 'reference_updates'):
        tr_updates = int(getattr(engine, 'reference_updates'))
    if hasattr(engine, 'rollbacks'):
        tr_rollbacks = int(getattr(engine, 'rollbacks'))

    def _lat_stats(arr: list):
        if not arr:
            return None
        a = np.asarray(arr, dtype=np.float64)
        return {
            'count': int(len(a)),
            'p50_s': round(float(np.percentile(a, 50)), 6),
            'p95_s': round(float(np.percentile(a, 95)), 6),
            'p99_s': round(float(np.percentile(a, 99)), 6),
            'max_s': round(float(a.max()), 6),
        }

    real_wall_latency = (
        None if args.stdin_pcap else {
            'definition': 'emitted_wall_epoch (time.time() right after window scoring) minus packet epoch_time from live tcpdump.',
            'all_packets': _lat_stats(wall_lat_all),
            'alert_packets': _lat_stats(wall_lat_alerts),
        }
    )

    report = {
        'started_at_utc': started_utc,
        'finished_at_utc': finished_utc,
        'elapsed_seconds': round(elapsed_s, 3),
        'stdin_pcap': bool(args.stdin_pcap),
        'iface': args.iface,
        'filter': args.filter,
        'precision': args.precision,
        'ort_threads': int(args.ort_threads),
        'conformal_eefp': conformal_eefp,
        'pure_ai': pure_ai_mode,
        'strict_pure_ai': strict_pure_ai_mode,
        'eefp_artifact_path': eefp_artifact_path_str,
        'eefp_artifact_version': eefp_artifact_version_str,
        'eefp_artifact_sha256': eefp_artifact_sha256_str,
        'adaptive_behavior': adaptive_behavior,
        'at_v2': at_v2,
        'max_packets': int(args.max_packets),
        'max_buffer_seconds': float(args.max_buffer_seconds),
        'adaptive_flush_seconds': float(args.adaptive_flush_seconds),
        'queue_size': int(args.queue_size),
        'reader_packets': int(reader_stats['reader_packets']),
        'packets_ingested': int(pkt_id),
        'packets_emitted': int(total_emitted),
        'queue_dropped_packets': int(reader_stats['queue_dropped_packets']),
        'queue_drop_pct': round(100.0 * reader_stats['queue_dropped_packets'] / max(1, reader_stats['reader_packets']), 4),
        'max_queue_depth': int(reader_stats['max_queue_depth']),
        'windows_flushed': int(windows_flushed),
        'operational_alerts': int(total_alerts),
        'early_exit_rate': round(float(total_ee) / max(1, total_emitted), 6),
        'reference_updates': tr_updates,
        'rollbacks': tr_rollbacks,
        'peak_rss_mb': round(float(peak_rss), 2),
        'dequeue_rates': dequeue_rates,
        'reader_arrival_rates': reader_arrival_rates,
        'processed_pkt_ts_rates': processed_pkt_ts_rates,
        'real_wall_clock_latency_s': real_wall_latency,
        'tcpdump_stats': td_stats,
        'mosquitto_before': mosq_before,
        'mosquitto_after': mosq_after,
        'telemetry_before': tel_before,
        'telemetry_after': tel_after,
    }
    (out_dir / 'LIVE_CAPTURE_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'LIVE_CAPTURE_REPORT.md').write_text(_render_markdown(report), encoding='utf-8')
    print(
        f'\n[LIVE-EVAL DONE] ingested={pkt_id:,} | emitted={total_emitted:,} | '
        f'q_drop={report["queue_dropped_packets"]:,} ({report["queue_drop_pct"]:.2f}%) | '
        f'k_drop={td_stats.get("packets_dropped_by_kernel")} | '
        f'peak_dequeue={dequeue_rates["peak_dequeue_rate_1s"]:,} pkt/s | '
        f'reader_ts_peak={reader_arrival_rates["pkt_ts_peak_1s"]:,} pkt/s | '
        f'RSS={peak_rss:.2f}MB | saved={out_dir / "LIVE_CAPTURE_REPORT.md"}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
