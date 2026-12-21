# -*- coding: utf-8 -*-
"""T5.4 Maximum Throughput & Packet-Drop Stress Benchmark (Hình 3).

Injects PCAP traffic at stepped packet rates (e.g. 200, 500, 800, 1000, 1200, 1500, 2000 pps)
into the full V8.5.2 + T3 Conformal SessionBuffer pipeline, measuring:
  - Achieved processing throughput (pkt/s)
  - Packet drop rate (%, bounded queue overflow + tcpdump kernel drops in tcpreplay mode)
  - Process CPU utilization (% of 1 core + system CPU%)
  - Peak RSS (MB) and Raspberry Pi 4 SoC temperature / throttle flags (`vcgencmd`)
  - Power measurement honestly recorded as NOT_MEASURED without an external USB meter.

Supports both:
  - `tcpreplay` mode (Linux live `tcpdump -i <iface>` + `tcpreplay --pps=...`)
  - `paced` mode (real-time monotonic deadline pacer into a bounded queue)
"""
import argparse
import datetime
import json
import os
import queue
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


def _run_internal_pacer(preload_bin: Path, target_pps: float, duration_s: float) -> int:
    raw = preload_bin.read_bytes()
    items = []
    pos = 0
    total_len = len(raw)
    while pos + 8 <= total_len:
        link, cap = struct.unpack_from('<II', raw, pos)
        pos += 8
        frame = struct.pack('<II', link, cap) + raw[pos:pos + cap]
        pos += cap
        items.append(frame)
    if not items:
        raise ValueError('Empty preloaded binary stream')

    sys.stderr.write('READY\n')
    sys.stderr.flush()

    out = sys.stdout.buffer
    n_items = len(items)
    idx = 0
    offered = 0
    interval = 1.0 / float(target_pps)
    t_start = time.perf_counter()
    deadline_end = t_start + float(duration_s)
    try:
        while True:
            target_t = t_start + offered * interval
            if target_t >= deadline_end:
                break
            now = time.perf_counter()
            rem = target_t - now
            if rem > 0.002:
                time.sleep(rem - 0.001)
            while time.perf_counter() < target_t:
                pass
            out.write(items[idx])
            out.flush()
            idx = (idx + 1) % n_items
            offered += 1
    except BrokenPipeError:
        pass
    finally:
        try:
            out.close()
        except Exception:
            pass
    sys.stderr.write(json.dumps({'offered': offered}) + '\n')
    sys.stderr.flush()
    return 0


if __name__ == '__main__' and '--_internal-pacer' in sys.argv:
    _pp = argparse.ArgumentParser(add_help=False)
    _pp.add_argument('--_internal-pacer', action='store_true')
    _pp.add_argument('--_preloaded-bin', type=Path, required=True)
    _pp.add_argument('--_rate', type=float, required=True)
    _pp.add_argument('--_duration', type=float, required=True)
    _pa, _ = _pp.parse_known_args()
    raise SystemExit(_run_internal_pacer(_pa._preloaded_bin, _pa._rate, _pa._duration))


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from runtime.config_loader import load_config
from runtime.controller import build_engine
from runtime.core.onnx_backend import DEFAULT_PRECISION
from runtime.io.packet_io import open_capture
from runtime.io.session_stream import SessionBuffer
from t5_rpi4_ablation import read_rpi4_telemetry

try:
    import psutil
except ImportError:
    psutil = None

from live_ids import PCAP_MAGICS, _read_exact


def _rss_mb():
    if psutil is None:
        return 0.0
    try:
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def _build_stream(precision: str, ort_threads: int, conformal_eefp: bool, adaptive_behavior: bool, realtime_profile: bool):
    os.environ['V8_PRECISION'] = precision
    os.environ['V8_ORT_THREADS'] = str(max(1, ort_threads))
    cfg = load_config()
    rt = cfg['runtime']
    engine = build_engine(
        policy=str(rt.get('policy', 'bounded_routed')),
        adaptation=True,
        session_mode=str(rt.get('session_mode', 'guard')),
        seed=int(cfg.get('seed', 20261102)),
    )
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = True
    if hasattr(engine, 'eefp_enabled'):
        engine.eefp_enabled = True
        if conformal_eefp:
            from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
            engine.conformal_eefp = True
            engine.eefp = ConformalEEFPPredictor(EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_conformal.pkl')
        else:
            from runtime.early_exit.eefp_predictor import EEFPPredictor
            engine.conformal_eefp = False
            engine.eefp = EEFPPredictor(EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_model.pkl')

    max_pkts = 256 if realtime_profile else 1000
    max_wait = 5.0 if realtime_profile else 30.0
    af_sec = 2.0 if realtime_profile else None
    return SessionBuffer(
        engine,
        max_packets=max_pkts,
        max_wait_seconds=max_wait,
        session_mode='guard',
        early_session_alerts=True,
        early_probe_policy='event',
        adaptive_flush_seconds=af_sec,
        adaptive_behavior=adaptive_behavior,
    )


def preload_packets_to_bin(pcap_paths: list, bin_path: Path, max_preload: int = 50000) -> int:
    count = 0
    with bin_path.open('wb') as wf:
        for pcap_path in pcap_paths:
            with pcap_path.open('rb') as src:
                link, packets, _ = open_capture(src)
                link_i = int(link)
                for _ts, pkt in packets:
                    b = bytes(pkt)
                    wf.write(struct.pack('<II', link_i, len(b)))
                    wf.write(b)
                    count += 1
                    if count >= max_preload:
                        return count
    if count == 0:
        raise ValueError(f'No packets loaded from {pcap_paths}')
    return count


def run_paced_step(preload_bin: Path, target_pps: float, duration_s: float, queue_size: int,
                   precision: str, ort_threads: int, conformal_eefp: bool, adaptive_behavior: bool,
                   realtime_profile: bool) -> dict:
    stream = _build_stream(precision, ort_threads, conformal_eefp, adaptive_behavior, realtime_profile)
    q = queue.Queue(maxsize=queue_size)
    stop_ev = threading.Event()
    stats = {'offered': 0, 'queue_drops': 0, 'processed': 0, 'peak_rss_mb': _rss_mb()}
    pre_tel = read_rpi4_telemetry()
    proc = psutil.Process(os.getpid()) if psutil else None

    pacer_cmd = [
        sys.executable, str(Path(__file__).resolve()),
        '--_internal-pacer',
        '--_preloaded-bin', str(preload_bin),
        '--_rate', str(target_pps),
        '--_duration', str(duration_s),
    ]
    pacer_proc = subprocess.Popen(pacer_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_lines = []
    ready_line = ''
    while True:
        raw_line = pacer_proc.stderr.readline()
        if not raw_line:
            break
        line = raw_line.decode('utf-8', errors='ignore').strip()
        if line == 'READY':
            ready_line = line
            break
        if line:
            stderr_lines.append(line)
    if ready_line != 'READY':
        pacer_proc.kill()
        err_rest = pacer_proc.stderr.read().decode('utf-8', errors='ignore')
        pacer_proc.wait(timeout=5)
        joined = '\n'.join(stderr_lines + ([err_rest] if err_rest else []))
        raise RuntimeError(f'Internal pacer failed to start: {joined!r}')

    def reader_thr():
        try:
            stdout = pacer_proc.stdout
            while True:
                hdr = _read_exact(stdout, 8)
                if len(hdr) < 8:
                    break
                link, cap = struct.unpack('<II', hdr)
                buf = _read_exact(stdout, cap)
                if len(buf) < cap:
                    break
                stats['offered'] += 1
                try:
                    q.put_nowait((link, buf))
                except queue.Full:
                    stats['queue_drops'] += 1
        finally:
            stop_ev.set()

    def consumer():
        pkt_id = 0
        t_c0 = time.monotonic()
        while not (stop_ev.is_set() and q.empty()):
            try:
                link, buf = q.get(timeout=0.02)
            except queue.Empty:
                if stream.deadline is not None:
                    now_c = max(stream.watermark, time.monotonic() - t_c0)
                    if now_c >= stream.deadline:
                        stream.poll(now_c)
                continue
            clk = max(stream.watermark, time.monotonic() - t_c0)
            stream.push_packet(buf, link, pkt_id, clk, {'file_index': 0, 'local_packet_index': pkt_id, 'epoch_time': clk})
            pkt_id += 1
            stats['processed'] += 1
            if stats['processed'] % 500 == 0:
                stats['peak_rss_mb'] = max(stats['peak_rss_mb'], _rss_mb())
        stream.finish_input()
        stats['peak_rss_mb'] = max(stats['peak_rss_mb'], _rss_mb())

    if proc:
        ct0 = proc.cpu_times()
        psutil.cpu_percent(interval=None)
    wall0 = time.perf_counter()
    c_thr = threading.Thread(target=consumer, daemon=True)
    r_thr = threading.Thread(target=reader_thr, daemon=True)
    c_thr.start()
    r_thr.start()
    r_thr.join()
    c_thr.join()
    wall_s = max(1e-6, time.perf_counter() - wall0)
    pacer_stderr = pacer_proc.stderr.read().decode('utf-8', errors='ignore').strip()
    pacer_proc.wait(timeout=5)
    if pacer_stderr:
        try:
            meta = json.loads(pacer_stderr.splitlines()[-1])
            stats['offered'] = max(stats['offered'], int(meta.get('offered', 0)))
        except Exception:
            pass

    proc_cpu_pct = None
    sys_cpu_pct = None
    if proc:
        ct1 = proc.cpu_times()
        cpu_used = (ct1.user - ct0.user) + (ct1.system - ct0.system)
        proc_cpu_pct = round(100.0 * cpu_used / wall_s, 2)
        sys_cpu_pct = float(psutil.cpu_percent(interval=None))

    post_tel = read_rpi4_telemetry()
    total_offered = max(1, stats['offered'])
    drop_pct = 100.0 * stats['queue_drops'] / total_offered
    return {
        'mode': 'paced_multiprocess',
        'target_pps': float(target_pps),
        'duration_s': float(duration_s),
        'wall_seconds': round(wall_s, 3),
        'offered_packets': int(stats['offered']),
        'offered_pps': round(stats['offered'] / wall_s, 2),
        'processed_packets': int(stats['processed']),
        'achieved_pps': round(stats['processed'] / wall_s, 2),
        'queue_drops': int(stats['queue_drops']),
        'kernel_drops': 0,
        'drop_pct': round(drop_pct, 3),
        'proc_cpu_pct': proc_cpu_pct,
        'sys_cpu_pct': sys_cpu_pct,
        'peak_rss_mb': float(stats['peak_rss_mb']),
        'pre_temp_c': pre_tel['temp_c'],
        'post_temp_c': post_tel['temp_c'],
        'throttled': post_tel['throttled'],
    }


def run_tcpreplay_step(pcap_path: Path, iface: str, target_pps: float, duration_s: float, queue_size: int,
                       precision: str, ort_threads: int, conformal_eefp: bool, adaptive_behavior: bool,
                       realtime_profile: bool) -> dict:
    stream = _build_stream(precision, ort_threads, conformal_eefp, adaptive_behavior, realtime_profile)
    q = queue.Queue(maxsize=queue_size)
    stop_ev = threading.Event()
    stats = {'captured': 0, 'queue_drops': 0, 'processed': 0, 'peak_rss_mb': _rss_mb()}
    pre_tel = read_rpi4_telemetry()
    proc = psutil.Process(os.getpid()) if psutil else None

    tcpdump_cmd = ['tcpdump', '-l', '-n', '-U', '-s', '0', '-w', '-', '-i', iface, 'tcp port 1883 or udp or icmp or arp']
    tcpdump_proc = subprocess.Popen(tcpdump_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def reader_thr():
        try:
            hdr = _read_exact(tcpdump_proc.stdout, 24)
            if len(hdr) < 24 or hdr[:4] not in PCAP_MAGICS:
                return
            endian, _ = PCAP_MAGICS[hdr[:4]]
            link = struct.unpack_from(endian + 'I', hdr, 20)[0]
            while not stop_ev.is_set():
                ph = _read_exact(tcpdump_proc.stdout, 16)
                if len(ph) < 16:
                    break
                _, _, cap, _ = struct.unpack(endian + 'IIII', ph)
                data = _read_exact(tcpdump_proc.stdout, cap)
                if len(data) < cap:
                    break
                if link == 276 and len(data) >= 20:
                    eff_link, data = 1, b'\x00' * 12 + data[0:2] + data[20:]
                else:
                    eff_link = link
                stats['captured'] += 1
                try:
                    q.put_nowait((eff_link, data))
                except queue.Full:
                    stats['queue_drops'] += 1
        except Exception:
            pass

    def consumer():
        pkt_id = 0
        t_c0 = time.monotonic()
        while not (stop_ev.is_set() and q.empty()):
            try:
                link, buf = q.get(timeout=0.02)
            except queue.Empty:
                continue
            clk = max(stream.watermark, time.monotonic() - t_c0)
            stream.push_packet(buf, link, pkt_id, clk, {'file_index': 0, 'local_packet_index': pkt_id, 'epoch_time': clk})
            pkt_id += 1
            stats['processed'] += 1
            if stats['processed'] % 500 == 0:
                stats['peak_rss_mb'] = max(stats['peak_rss_mb'], _rss_mb())
        stream.finish_input()
        stats['peak_rss_mb'] = max(stats['peak_rss_mb'], _rss_mb())

    import struct
    r_thr = threading.Thread(target=reader_thr, daemon=True)
    c_thr = threading.Thread(target=consumer, daemon=True)
    r_thr.start()
    c_thr.start()
    time.sleep(0.4)

    if proc:
        ct0 = proc.cpu_times()
        psutil.cpu_percent(interval=None)
    wall0 = time.perf_counter()
    replay_cmd = ['tcpreplay', '--quiet', '--loop=0', f'--pps={float(target_pps):.1f}', f'--duration={int(max(1, round(duration_s)))}', '-i', iface, str(pcap_path)]
    subprocess.run(replay_cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wall_s = max(1e-6, time.perf_counter() - wall0)
    time.sleep(0.3)
    stop_ev.set()
    tcpdump_proc.send_signal(signal.SIGINT)
    _, td_err = tcpdump_proc.communicate(timeout=5)
    r_thr.join(timeout=2)
    c_thr.join(timeout=2)

    td_text = td_err.decode('utf-8', errors='ignore') if td_err else ''
    k_match = re.search(r'(\d+)\s+packets?\s+dropped by kernel', td_text)
    kernel_drops = int(k_match.group(1)) if k_match else 0

    proc_cpu_pct = None
    sys_cpu_pct = None
    if proc:
        ct1 = proc.cpu_times()
        cpu_used = (ct1.user - ct0.user) + (ct1.system - ct0.system)
        proc_cpu_pct = round(100.0 * cpu_used / wall_s, 2)
        sys_cpu_pct = float(psutil.cpu_percent(interval=None))

    post_tel = read_rpi4_telemetry()
    total_offered = max(1, stats['captured'] + kernel_drops)
    drop_pct = 100.0 * (stats['queue_drops'] + kernel_drops) / total_offered
    return {
        'mode': f'tcpreplay:{iface}',
        'target_pps': float(target_pps),
        'duration_s': float(duration_s),
        'wall_seconds': round(wall_s, 3),
        'offered_packets': int(total_offered),
        'offered_pps': round(total_offered / wall_s, 2),
        'processed_packets': int(stats['processed']),
        'achieved_pps': round(stats['processed'] / wall_s, 2),
        'queue_drops': int(stats['queue_drops']),
        'kernel_drops': int(kernel_drops),
        'drop_pct': round(drop_pct, 3),
        'proc_cpu_pct': proc_cpu_pct,
        'sys_cpu_pct': sys_cpu_pct,
        'peak_rss_mb': float(stats['peak_rss_mb']),
        'pre_temp_c': pre_tel['temp_c'],
        'post_temp_c': post_tel['temp_c'],
        'throttled': post_tel['throttled'],
    }


def plot_throughput_curve(rows: list, png_path: Path, pdf_path: Path) -> None:
    targets = [r['target_pps'] for r in rows]
    achieved = [r['achieved_pps'] for r in rows]
    drops = [r['drop_pct'] for r in rows]
    cpus = [r['proc_cpu_pct'] if r['proc_cpu_pct'] is not None else 0.0 for r in rows]
    rss = [r['peak_rss_mb'] for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 6.8), sharex=True)
    ax1.plot(targets, targets, '--', color='gray', alpha=0.6, label='Ideal Linear (Offered Rate)')
    ax1.plot(targets, achieved, '-o', color='#1f77b4', lw=2, label='Achieved Throughput (pkt/s)')
    ax1.set_ylabel('Achieved Rate (pkt/s)', color='#1f77b4')
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1_r = ax1.twinx()
    ax1_r.plot(targets, drops, '-s', color='#d62728', lw=1.8, label='Packet Drop (%)')
    ax1_r.set_ylabel('Packet Drop Rate (%)', color='#d62728')
    ax1_r.set_ylim(-2, max([10.0] + drops) * 1.15)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8.5)
    ax1.set_title('T5.4 Throughput Stress Curve: Offered vs. Achieved Rate & Drops')

    ax2.plot(targets, cpus, '-^', color='#2ca02c', lw=2, label='Process CPU (% of 1 core)')
    ax2.set_ylabel('Process CPU (%)', color='#2ca02c')
    ax2.set_xlabel('Target Injection Rate (pkt/s)')
    ax2.grid(True, linestyle='--', alpha=0.4)
    ax2_r = ax2.twinx()
    ax2_r.plot(targets, rss, '-d', color='#9467bd', lw=1.6, label='Peak RSS (MB)')
    ax2_r.set_ylabel('Peak RSS (MB)', color='#9467bd')
    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2_r.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, loc='upper left', fontsize=8.5)

    fig.tight_layout()
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)


def render_markdown(report: dict) -> str:
    lines = [
        '# Báo cáo T5.4 — Thử tải Thông lượng Tối đa & Mất gói (Hình 3)',
        '',
        f'- **Thời điểm:** `{report["evaluated_at_utc"]}`',
        f'- **Chế độ bơm gói:** `{report["mode_used"]}`, `precision={report["precision"]}`, `queue_size={report["queue_size"]}`',
        f'- **Thông lượng tối đa không mất gói (<1% drop):** `{report["max_sustained_pps"]:.1f} pkt/s`',
        f'- **Đo năng lượng (J/gói):** `{report["power_measurement"]["status"]}` ({report["power_measurement"]["reason"]})',
        '',
        '| Mức tải mục tiêu (pkt/s) | Tốc độ bơm thực (pkt/s) | Tốc độ xử lý (pkt/s) | Mất gói (%) | CPU Process (%) | Sys CPU (%) | Peak RSS (MB) | Nhiệt độ sau (°C) | Throttled |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|:---:|',
    ]
    for r in report['steps']:
        cpu_s = f'{r["proc_cpu_pct"]:.1f}' if r['proc_cpu_pct'] is not None else 'N/A'
        sys_s = f'{r["sys_cpu_pct"]:.1f}' if r['sys_cpu_pct'] is not None else 'N/A'
        tmp_s = f'{r["post_temp_c"]:.1f}' if r['post_temp_c'] is not None else 'N/A'
        thr_s = r['throttled'] or 'N/A'
        lines.append(
            f'| {r["target_pps"]:.0f} | {r["offered_pps"]:.1f} | {r["achieved_pps"]:.1f} | {r["drop_pct"]:.3f}% | '
            f'{cpu_s} | {sys_s} | {r["peak_rss_mb"]:.2f} | {tmp_s} | `{thr_s}` |'
        )
    return '\n'.join(lines) + '\n'


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pcap', nargs='+', type=Path, default=[])
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 't5_throughput')
    p.add_argument('--rates', nargs='+', type=float, default=[200, 500, 800, 1000, 1200, 1500, 2000])
    p.add_argument('--duration', type=float, default=15.0)
    p.add_argument('--mode', choices=['auto', 'tcpreplay', 'paced'], default='auto')
    p.add_argument('--iface', default='lo')
    p.add_argument('--precision', default=DEFAULT_PRECISION)
    p.add_argument('--ort-threads', type=int, default=1)
    p.add_argument('--queue-size', type=int, default=2048)
    p.add_argument('--no-conformal-eefp', action='store_true')
    p.add_argument('--no-adaptive-behavior', action='store_true')
    p.add_argument('--realtime-profile', action='store_true')
    p.add_argument('--_internal-pacer', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--_preloaded-bin', type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument('--_rate', type=float, default=500.0, help=argparse.SUPPRESS)
    p.add_argument('--_duration', type=float, default=5.0, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._internal_pacer:
        return _run_internal_pacer(args._preloaded_bin, args._rate, args._duration)

    if not args.pcap:
        raise SystemExit('--pcap is required')

    out_dir = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pcap_paths = [p_item.resolve() for p_item in args.pcap]
    for pcap_path in pcap_paths:
        if not pcap_path.is_file():
            raise FileNotFoundError(f'Missing PCAP: {pcap_path}')

    has_tcpreplay = bool(shutil.which('tcpreplay') and shutil.which('tcpdump') and sys.platform.startswith('linux'))
    use_tcpreplay = (args.mode == 'tcpreplay') or (args.mode == 'auto' and has_tcpreplay)
    if args.mode == 'tcpreplay' and not has_tcpreplay:
        raise SystemExit('--mode tcpreplay requested, but tcpreplay/tcpdump not available on this host')

    mode_used = f'tcpreplay:{args.iface}' if use_tcpreplay else 'paced_multiprocess'
    preload_bin = None
    if not use_tcpreplay:
        preload_bin = out_dir / '_preloaded_stream.bin'
        preload_packets_to_bin(pcap_paths, preload_bin)
    conformal_on = not args.no_conformal_eefp
    adapt_on = not args.no_adaptive_behavior

    rows = []
    try:
        for rate in sorted(args.rates):
            print(f'[T5-STRESS] Running rate={rate:.0f} pps ({mode_used}, duration={args.duration}s)...', flush=True)
            if use_tcpreplay:
                res = run_tcpreplay_step(
                    pcap_paths[0], args.iface, rate, args.duration, args.queue_size,
                    args.precision, args.ort_threads, conformal_on, adapt_on, args.realtime_profile,
                )
            else:
                res = run_paced_step(
                    preload_bin, rate, args.duration, args.queue_size,
                    args.precision, args.ort_threads, conformal_on, adapt_on, args.realtime_profile,
                )
            rows.append(res)
            print(
                f'  [rate={rate:.0f}] offered={res["offered_pps"]:.1f} pps achieved={res["achieved_pps"]:.1f} pps '
                f'drop={res["drop_pct"]:.2f}% cpu={res["proc_cpu_pct"]}% rss={res["peak_rss_mb"]:.2f}MB',
                flush=True,
            )
    finally:
        if preload_bin is not None and preload_bin.is_file():
            preload_bin.unlink()

    sustained = [r['achieved_pps'] for r in rows if r['drop_pct'] < 1.0]
    max_sustained = max(sustained) if sustained else 0.0

    png_path = out_dir / 'T5_THROUGHPUT_CURVE.png'
    pdf_path = out_dir / 'T5_THROUGHPUT_CURVE.pdf'
    plot_throughput_curve(rows, png_path, pdf_path)

    report = {
        'evaluated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'pcap': [str(p_item) for p_item in pcap_paths],
        'mode_used': mode_used,
        'precision': args.precision,
        'ort_threads': int(args.ort_threads),
        'queue_size': int(args.queue_size),
        'conformal_eefp': conformal_on,
        'adaptive_behavior': adapt_on,
        'realtime_profile': bool(args.realtime_profile),
        'max_sustained_pps': float(max_sustained),
        'power_measurement': {
            'status': 'NOT_MEASURED',
            'reason': 'No USB power meter (UM25C) or INA219 hardware sensor available',
        },
        'steps': rows,
        'figure_png': str(png_path),
        'figure_pdf': str(pdf_path),
    }
    (out_dir / 'T5_THROUGHPUT_STRESS.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'T5_THROUGHPUT_STRESS.md').write_text(render_markdown(report), encoding='utf-8')
    print(f'[T5-STRESS DONE] Saved -> {out_dir / "T5_THROUGHPUT_STRESS.md"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
