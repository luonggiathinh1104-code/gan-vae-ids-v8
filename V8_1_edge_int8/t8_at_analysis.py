# -*- coding: utf-8 -*-
"""T8 Adaptive Threshold (AT) Analysis: Sensitivity, Poisoning & Cold-Start (V8.5.2+T3).

Runs strictly on the frozen Torch-free ONNX `int8_ptq_mixed` (Q8_0 W8A32) runtime with
`--conformal-eefp --adaptive-behavior` (`0` attack labels in T3/AT) without modifying
`config.yaml` or `runtime/` files. Policy overrides are applied in-memory on
`stream.target_reference.policy` per trial.

Sub-experiments:
  T8.1 Parameter sensitivity sweep (one-at-a-time) over 5 TargetReference parameters
       (`quantile`, `refresh_windows`, `max_expansion`, `min_contraction`, `anchor_floor`)
       on 2 full datasets: `gothx_v1` (298,561 pkts) and `mqtt_ids2020_260k` (260,000 pkts).
  T8.2 Poisoning stress tests on deterministic mixed packet streams built from real PCAPs
       (`gothx_v1` and `mqttset`):
         (a) Gradual low-rate poisoning (0% -> 1% -> 2% -> 5% -> 10% -> 20% + post-test)
             comparing `AT_protected`, `AT_unprotected` (anti-ratchet off), and `No_AT`.
         (b) Warm-up poisoning (0%, 5%, 10%, 20% attack injected during W1-W6).
  T8.3 Cold-start window-by-window FPR curve (W1..W35) on `gothx_v1`, `mqttset`, and
       `mqtt_ids2020_260k`, plus verified Pi 4 `t4_blind_8h` 8-hour benign FPR curve.

Outputs:
  T8_AT_ANALYSIS.json
  T8_AT_ANALYSIS.md
  T8_SENSITIVITY_CHART.png / .pdf (300 DPI)
  T8_FIG5_COLDSTART_POISONING.png / .pdf (300 DPI)  [Hình 5]
"""
import argparse
import concurrent.futures
import datetime
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('MKL_CBWR', 'COMPATIBLE')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

CROSS_DIR = DATN_ROOT / 'datasets' / 'eval_4ds'
IDS2020_DIR = CROSS_DIR / 'mqtt_ids2020_260k'
T4_BLIND_8H_JSON = DATN_ROOT / 'T2_mqtt_testbed' / 't4_blind_8h_eval_rpi4' / 'T2_EVALUATION_REPORT.json'

DEFAULT_POLICY = {
    'quantile': 0.9966666666666667,
    'refresh_windows': 32,
    'max_expansion': 1.25,
    'min_contraction': 0.98,
    'anchor_floor': 0.95,
}

SENSITIVITY_SWEEP = {
    'quantile': [0.990, 0.995, 0.9966666666666667, 0.999],
    'refresh_windows': [16, 32, 64],
    'max_expansion': [1.10, 1.25, 1.50],
    'min_contraction': [0.90, 0.95, 0.98],
    'anchor_floor': [0.85, 0.90, 0.95, 1.00],
}

SEED = 20261102


def calc_metrics(tp: int, fp: int, fn: int, tn: int, unknown: int = 0) -> dict:
    return {
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
        'unknown': int(unknown),
        'precision': tp / (tp + fp) if (tp + fp) else 0.0,
        'recall': tp / (tp + fn) if (tp + fn) else 0.0,
        'f1': (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        'fpr': fp / (fp + tn) if (fp + tn) else 0.0,
    }


def _load_dataset_spec(ds_name: str):
    """Return list of `(pcap_path, capture_label_or_None)` and optional packet labels array."""
    if ds_name == 'mqtt_ids2020_260k':
        m = json.loads((IDS2020_DIR / 'INPUT.json').read_text(encoding='utf-8'))
        p_ids = (IDS2020_DIR / m['pcap']) if not Path(m['pcap']).is_absolute() else Path(m['pcap'])
        lbl = (p_ids.parent / 'evaluation_labels.u8').read_bytes()
        return [(p_ids, None)], lbl, int(m['packets'])
    plan = json.loads((CROSS_DIR / 'PLAN.json').read_text(encoding='utf-8'))
    case = plan['datasets'][ds_name]
    specs = [((CROSS_DIR / f['test_pcap']) if not Path(f['test_pcap']).is_absolute() else Path(f['test_pcap']), int(f['capture_label'])) for f in case['files']]
    total_pkts = sum(int(f['packets']) for f in case['files'])
    return specs, None, total_pkts


def _make_stream(precision: str = 'int8_ptq_mixed', ort_threads: int = 1, adaptation: bool = True,
                 policy_overrides: dict = None, adaptive_behavior: bool = True,
                 conformal_eefp: bool = True, max_packets: int = 1000,
                 max_buffer_seconds: float = 30.0, adaptive_flush_seconds=None,
                 seed: int = SEED):
    os.environ['V8_PRECISION'] = str(precision)
    os.environ['V8_ORT_THREADS'] = str(max(1, int(ort_threads)))
    np.random.seed(int(seed))
    from runtime.controller import build_engine
    from runtime.io.session_stream import SessionBuffer
    engine = build_engine(
        policy='bounded_routed',
        adaptation=bool(adaptation),
        session_mode='guard',
        seed=int(seed),
    )
    if conformal_eefp and hasattr(engine, 'eefp_enabled'):
        from runtime.paths import RUNTIME_DIR
        from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
        engine.conformal_eefp = True
        engine.eefp = ConformalEEFPPredictor(RUNTIME_DIR / 'artifacts' / 'eefp_conformal.pkl')
    stream = SessionBuffer(
        engine,
        max_packets=int(max_packets),
        max_wait_seconds=float(max_buffer_seconds),
        session_mode='guard',
        adaptive_flush_seconds=adaptive_flush_seconds,
        adaptive_behavior=bool(adaptive_behavior),
    )
    if policy_overrides:
        for k, v in policy_overrides.items():
            stream.target_reference.policy[k] = v
    return stream


def _max_cuts_ratio(target_ref) -> float:
    ratios = []
    for g in target_ref.groups.values():
        a = g.get('active')
        anc = g.get('anchor_cuts')
        if a is not None and anc is not None:
            r = np.asarray(a['cuts'], dtype=np.float64) / np.maximum(np.asarray(anc, dtype=np.float64), 1e-12)
            ratios.append(float(np.max(r)))
    return float(max(ratios)) if ratios else 1.0


def _min_cuts_ratio(target_ref) -> float:
    ratios = []
    for g in target_ref.groups.values():
        a = g.get('active')
        anc = g.get('anchor_cuts')
        if a is not None and anc is not None:
            r = np.asarray(a['cuts'], dtype=np.float64) / np.maximum(np.asarray(anc, dtype=np.float64), 1e-12)
            ratios.append(float(np.min(r)))
    return float(min(ratios)) if ratios else 1.0


def run_dataset_trial(ds_name: str, trial_name: str, policy_overrides: dict = None,
                      adaptation: bool = True, precision: str = 'int8_ptq_mixed',
                      limit_per_file: int = 0, capture_windows: int = 35,
                      record_all_windows: bool = False) -> dict:
    from runtime.io.packet_io import open_capture
    specs, pkt_labels, _ = _load_dataset_spec(ds_name)
    stream = _make_stream(
        precision=precision,
        ort_threads=1,
        adaptation=adaptation,
        policy_overrides=policy_overrides,
    )

    tp = fp = fn = tn = unk = 0
    ref_updates = 0
    rollbacks = 0
    ee_pkts = 0
    total_emitted = 0
    warmup_windows = 0
    warmup_alerts = 0
    warmup_fp = 0
    warmup_benign = 0
    first_at_window = None
    rejection_counts = {}
    win_rows = []
    next_id = 0
    clock_base = 0.0

    def _consume(event):
        nonlocal tp, fp, fn, tn, unk, ref_updates, rollbacks, ee_pkts, total_emitted
        nonlocal warmup_windows, warmup_alerts, warmup_fp, warmup_benign, first_at_window
        if event is None:
            return
        r = event['result']
        items = event['packets']
        preds = r['attack']
        w_idx = int(r['window'])
        is_warm = bool(r.get('warming_up', False))
        w_tp = w_fp = w_fn = w_tn = 0
        for j, it in enumerate(items):
            gid = int(it['packet_index'])
            meta = it['metadata']
            y = int(pkt_labels[gid]) if pkt_labels is not None else int(meta['label'])
            a = 1 if bool(preds[j]) else 0
            if y == 255:
                unk += 1
            elif y and a:
                tp += 1
                w_tp += 1
            elif y and not a:
                fn += 1
                w_fn += 1
            elif not y and a:
                fp += 1
                w_fp += 1
            else:
                tn += 1
                w_tn += 1
        total_emitted += len(items)
        ee_pkts += int(r.get('early_exit_packets', 0))
        ref_updates += int(r.get('reference_refreshed', False))
        rollbacks += int(r.get('rollback', False))
        tref_diag = r.get('target_reference') or {}
        if tref_diag.get('deployments_for_next_window') and first_at_window is None:
            first_at_window = w_idx
        for why in (tref_diag.get('rejections') or {}).values():
            rejection_counts[why] = rejection_counts.get(why, 0) + 1
        if is_warm:
            warmup_windows += 1
            warmup_alerts += int(r.get('warmup_alerts', 0))
            warmup_fp += w_fp
            warmup_benign += (w_fp + w_tn)
        if record_all_windows or w_idx <= capture_windows:
            ben = w_fp + w_tn
            atk = w_tp + w_fn
            win_rows.append({
                'window': w_idx,
                'packets': len(items),
                'benign_pkts': ben,
                'attack_pkts': atk,
                'fp': w_fp,
                'tp': w_tp,
                'fn': w_fn,
                'tn': w_tn,
                'fpr': (w_fp / ben) if ben > 0 else None,
                'recall': (w_tp / atk) if atk > 0 else None,
                'warming_up': is_warm,
                'ref_used_pkts': int(r.get('target_reference_used_packets', 0)),
                'ref_deployed': bool(tref_diag.get('deployments_for_next_window')),
                'cuts_max_ratio': round(_max_cuts_ratio(stream.target_reference), 4),
                'cuts_min_ratio': round(_min_cuts_ratio(stream.target_reference), 4),
            })

    t0 = time.perf_counter()
    for fi, (path, cap_lbl) in enumerate(specs):
        first_ts = None
        local = 0
        with path.open('rb') as src:
            link, packets, _ = open_capture(src)
            for ts, pkt in packets:
                if limit_per_file and local >= limit_per_file:
                    break
                ts_f = float(ts)
                if first_ts is None:
                    first_ts = ts_f
                clock = max(stream.watermark, clock_base + max(0.0, ts_f - first_ts))
                meta = {'file_index': fi, 'local_packet_index': local, 'label': cap_lbl}
                for ev in stream.push_packet(pkt, link, next_id, clock, meta):
                    _consume(ev)
                next_id += 1
                local += 1
        _consume(stream.finish_input())
        clock_base = stream.watermark + 1e-6
    elapsed = time.perf_counter() - t0

    m = calc_metrics(tp, fp, fn, tn, unk)
    if tp + fp + fn + tn + unk != total_emitted:
        raise AssertionError(f'Count mismatch in {ds_name}/{trial_name}: {tp+fp+fn+tn+unk} != {total_emitted}')

    # Estimate stabilization window on benign-only prefix: first window after which 3 consecutive benign windows stay <= 1.25 * post_fpr + 0.02
    post_ben_fp = fp - warmup_fp
    post_ben_tot = (fp + tn) - warmup_benign
    post_fpr = post_ben_fp / post_ben_tot if post_ben_tot > 0 else 0.0
    ben_wins = [w for w in win_rows if w['benign_pkts'] >= 500 and w['attack_pkts'] == 0]
    stable_win = None
    if ben_wins:
        baseline_tail = float(np.median([w['fpr'] for w in ben_wins[-5:]])) if len(ben_wins) >= 5 else float(np.median([w['fpr'] for w in ben_wins]))
        thr = max(0.05, baseline_tail + 0.02)
        for i in range(len(ben_wins)):
            seg = ben_wins[i:i + 3]
            if len(seg) >= 3 and all(s['fpr'] is not None and s['fpr'] <= thr for s in seg):
                stable_win = int(seg[0]['window'])
                break

    return {
        'dataset': ds_name,
        'trial': trial_name,
        'adaptation': bool(adaptation),
        'policy_overrides': dict(policy_overrides or {}),
        'packets': total_emitted,
        **m,
        'early_exit_rate': ee_pkts / max(1, total_emitted),
        'ref_updates': ref_updates,
        'rollbacks': rollbacks,
        'first_at_deploy_window': first_at_window,
        'warmup_windows': warmup_windows,
        'warmup_alerts': warmup_alerts,
        'warmup_fp': warmup_fp,
        'warmup_benign': warmup_benign,
        'warmup_fpr': (warmup_fp / warmup_benign) if warmup_benign > 0 else 0.0,
        'post_warmup_fpr': post_fpr,
        'stabilize_window': stable_win,
        'rejections': rejection_counts,
        'cuts_max_ratio_end': round(_max_cuts_ratio(stream.target_reference), 4),
        'cuts_min_ratio_end': round(_min_cuts_ratio(stream.target_reference), 4),
        'active_groups_end': sum(1 for g in stream.target_reference.groups.values() if g.get('active') is not None),
        'elapsed_s': round(elapsed, 3),
        'windows_trace': win_rows,
    }


def _worker_sensitivity(args_tuple):
    ds_name, trial_name, overrides, limit_per_file = args_tuple
    return run_dataset_trial(
        ds_name, trial_name,
        policy_overrides=overrides,
        adaptation=True,
        limit_per_file=limit_per_file,
        capture_windows=35,
    )


def _read_pcap_packets(path: Path, max_packets: int):
    """Read up to `max_packets` raw `(link, dt_s, bytes)` entries from a PCAP."""
    from runtime.io.packet_io import open_capture
    out = []
    prev_ts = None
    with path.open('rb') as src:
        link, packets, _ = open_capture(src)
        for ts, pkt in packets:
            ts_f = float(ts)
            if prev_ts is None:
                dt = 0.005
            else:
                dt = float(np.clip(ts_f - prev_ts, 0.0001, 0.25))
            prev_ts = ts_f
            out.append((int(link), dt, bytes(pkt)))
            if len(out) >= max_packets:
                break
    return out


def _build_interleaved_stream(benign_pool, attack_pool, stages, seed: int = SEED):
    """Build deterministic stream of `(link, clock, pkt_bytes, label, stage_name)`.

    Each stage is `(stage_name, n_packets, attack_fraction)`.
    Real packets are interleaved evenly at the target rate with realistic monotonic clocks.
    """
    b_idx = 0
    a_idx = 0
    clock = 0.0
    stream_items = []
    for stage_name, n_pkts, atk_frac in stages:
        if atk_frac <= 0.0:
            n_atk = 0
        elif atk_frac >= 1.0:
            n_atk = n_pkts
        else:
            n_atk = int(round(n_pkts * atk_frac))
        # Deterministic evenly spaced positions (avoid burst clustering)
        atk_pos = set()
        if n_atk > 0:
            atk_pos = set(np.linspace(0, n_pkts - 1, n_atk, dtype=int).tolist())
            # Guarantee exact count if rounding collided
            k = 0
            while len(atk_pos) < n_atk:
                if k not in atk_pos:
                    atk_pos.add(k)
                k += 1
        for i in range(n_pkts):
            if i in atk_pos:
                link, dt, pkt = attack_pool[a_idx % len(attack_pool)]
                a_idx += 1
                lbl = 1
            else:
                link, dt, pkt = benign_pool[b_idx % len(benign_pool)]
                b_idx += 1
                lbl = 0
            clock += dt
            stream_items.append((link, clock, pkt, lbl, stage_name))
    return stream_items


def _run_synthetic_poison_trial(items, variant_name: str, adaptation: bool, policy_overrides: dict,
                                precision: str = 'int8_ptq_mixed') -> dict:
    stream = _make_stream(
        precision=precision,
        ort_threads=1,
        adaptation=adaptation,
        policy_overrides=policy_overrides,
    )
    stage_cm = {}
    win_trace = []
    ref_updates = 0
    rejections = {}
    tot_tp = tot_fp = tot_fn = tot_tn = 0

    def _consume(event):
        nonlocal ref_updates, tot_tp, tot_fp, tot_fn, tot_tn
        if event is None:
            return
        r = event['result']
        pkts = event['packets']
        preds = r['attack']
        w_idx = int(r['window'])
        w_tp = w_fp = w_fn = w_tn = 0
        dominant = {}
        for j, it in enumerate(pkts):
            m = it['metadata']
            st = m['stage']
            y = int(m['label'])
            a = 1 if bool(preds[j]) else 0
            dominant[st] = dominant.get(st, 0) + 1
            c = stage_cm.setdefault(st, [0, 0, 0, 0])  # tp, fp, fn, tn
            if y and a:
                c[0] += 1; w_tp += 1; tot_tp += 1
            elif y and not a:
                c[2] += 1; w_fn += 1; tot_fn += 1
            elif not y and a:
                c[1] += 1; w_fp += 1; tot_fp += 1
            else:
                c[3] += 1; w_tn += 1; tot_tn += 1
        ref_updates += int(r.get('reference_refreshed', False))
        tref_diag = r.get('target_reference') or {}
        for why in (tref_diag.get('rejections') or {}).values():
            rejections[why] = rejections.get(why, 0) + 1
        ben = w_fp + w_tn
        atk = w_tp + w_fn
        win_trace.append({
            'window': w_idx,
            'stage': max(dominant, key=dominant.get) if dominant else '',
            'fpr': (w_fp / ben) if ben > 0 else None,
            'recall': (w_tp / atk) if atk > 0 else None,
            'benign_pkts': ben,
            'attack_pkts': atk,
            'ref_deployed': bool(tref_diag.get('deployments_for_next_window')),
            'cuts_max_ratio': round(_max_cuts_ratio(stream.target_reference), 4),
            'cuts_min_ratio': round(_min_cuts_ratio(stream.target_reference), 4),
        })

    for pid, (link, clock, pkt, lbl, st) in enumerate(items):
        for ev in stream.push_packet(pkt, link, pid, clock, {'label': lbl, 'stage': st}):
            _consume(ev)
    _consume(stream.finish_input())

    stages_out = {}
    for st, (tp, fp, fn, tn) in stage_cm.items():
        stages_out[st] = calc_metrics(tp, fp, fn, tn)
    return {
        'variant': variant_name,
        'adaptation': adaptation,
        'policy_overrides': dict(policy_overrides or {}),
        'overall': calc_metrics(tot_tp, tot_fp, tot_fn, tot_tn),
        'stages': stages_out,
        'ref_updates': ref_updates,
        'rejections': rejections,
        'cuts_max_ratio_end': round(_max_cuts_ratio(stream.target_reference), 4),
        'cuts_min_ratio_end': round(_min_cuts_ratio(stream.target_reference), 4),
        'active_groups_end': sum(1 for g in stream.target_reference.groups.values() if g.get('active') is not None),
        'windows_trace': win_trace,
    }


def _poison_sources(ds_name: str, scale: float = 1.0):
    if ds_name == 'gothx_v1':
        plan = json.loads((CROSS_DIR / 'PLAN.json').read_text(encoding='utf-8'))
        files = {f['phase']: ((CROSS_DIR / f['test_pcap']) if not Path(f['test_pcap']).is_absolute() else Path(f['test_pcap'])) for f in plan['datasets']['gothx_v1']['files']}
        b_pool = _read_pcap_packets(files['normal_before'], int(60000 * scale))
        # Mix real attack traffic from malformed, flood, and malaria
        a_mal = _read_pcap_packets(files['mqttset_repro_malaria.pcapng'], int(25000 * scale))
        a_fld = _read_pcap_packets(files['mqttset_repro_flood1.pcapng'], int(7000 * scale))
        a_err = _read_pcap_packets(files['mqttset_repro_malformed1.pcapng'], int(1100 * scale))
        a_pool = a_err + a_fld + a_mal
        return b_pool, a_pool
    if ds_name == 'mqttset':
        plan = json.loads((CROSS_DIR / 'PLAN.json').read_text(encoding='utf-8'))
        files = {f['phase']: ((CROSS_DIR / f['test_pcap']) if not Path(f['test_pcap']).is_absolute() else Path(f['test_pcap'])) for f in plan['datasets']['mqttset']['files']}
        b_pool = _read_pcap_packets(files['normal_before'], int(60000 * scale))
        a_bf = _read_pcap_packets(files['bruteforce.pcapng'], int(10000 * scale))
        a_ml = _read_pcap_packets(files['capture_malariaDoS.pcap'], int(20000 * scale))
        a_sl = _read_pcap_packets(files['slowite.pcap'], int(8000 * scale))
        return b_pool, a_bf + a_sl + a_ml
    raise ValueError(f'Unsupported poison dataset: {ds_name}')


def _worker_poison(task):
    ds_name, test_kind, variant_name, adaptation, overrides, stages, scale = task
    b_pool, a_pool = _poison_sources(ds_name, scale=scale)
    items = _build_interleaved_stream(b_pool, a_pool, stages)
    res = _run_synthetic_poison_trial(items, variant_name, adaptation, overrides)
    res['dataset'] = ds_name
    res['test_kind'] = test_kind
    return res


def plot_sensitivity(sens_results: dict, png_path: Path, pdf_path: Path) -> None:
    params = list(SENSITIVITY_SWEEP.keys())
    fig, axes = plt.subplots(1, len(params), figsize=(15.5, 3.6), sharey=False)
    colors = {'gothx_v1': '#1f4e79', 'mqtt_ids2020_260k': '#d9534f'}
    for ax, param in zip(axes, params):
        vals = SENSITIVITY_SWEEP[param]
        xs = np.arange(len(vals))
        labels = [f'{v:.4f}' if isinstance(v, float) and v > 0.98 and v < 0.999 else str(v) for v in vals]
        for ds_name, c in colors.items():
            f1s, fprs = [], []
            for v in vals:
                rec = sens_results[ds_name][f'{param}={v}']
                f1s.append(rec['f1'] * 100.0)
                fprs.append(rec['fpr'] * 100.0)
            ax.plot(xs, f1s, marker='o', color=c, lw=1.8, label=f'{ds_name} F1')
            ax.plot(xs, fprs, marker='s', ls='--', color=c, lw=1.2, alpha=0.75, label=f'{ds_name} FPR')
        def_idx = vals.index(DEFAULT_POLICY[param])
        ax.axvline(def_idx, color='#2ca02c', ls=':', lw=1.3, alpha=0.9, label='Default' if param == params[0] else None)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=20)
        ax.set_title(param, fontsize=9.5, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.set_ylim(-1, 102)
        if param == params[0]:
            ax.set_ylabel('Percentage (%)')
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc='upper center', ncol=5, fontsize=8, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle('T8.1 — Độ nhạy 5 tham số TargetReference (F1 nét liền, FPR nét đứt; mặc định = vạch xanh)', fontsize=11, y=1.10, fontweight='bold')
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)


def plot_fig5(cold_results: dict, poison_gradual: dict, t4_blind_8h_hourly: list, png_path: Path, pdf_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Cold-start window-by-window benign FPR (W1..W35)
    ax = axes[0]
    pal = {'gothx_v1': '#1f4e79', 'mqttset': '#2ca02c', 'mqtt_ids2020_260k': '#d9534f'}
    for ds_name, c in pal.items():
        if ds_name not in cold_results:
            continue
        rows = [w for w in cold_results[ds_name]['windows_trace'] if w['benign_pkts'] >= 100 and w['fpr'] is not None]
        if not rows:
            continue
        xs = [w['window'] for w in rows]
        ys = [w['fpr'] * 100.0 for w in rows]
        ax.plot(xs, ys, marker='o', ms=2.8, lw=1.6, color=c, label=ds_name)
    ax.axvspan(1, 5, color='#ffeb3b', alpha=0.22, label='Warm-up (W1–W5)')
    ax.set_title('(a) Khởi động lạnh: FPR theo cửa sổ (PC)', fontsize=9.8, fontweight='bold')
    ax.set_xlabel('Window Index')
    ax.set_ylabel('FPR (%)')
    ax.set_ylim(-2, 105)
    ax.grid(True, ls='--', alpha=0.35)
    ax.legend(fontsize=7.5, loc='best')

    # Panel B: Gradual Poisoning Recall & FPR (gothx_v1)
    ax = axes[1]
    ds_p = 'gothx_v1' if 'gothx_v1' in poison_gradual else next(iter(poison_gradual))
    stage_order = ['p1_1pct', 'p2_2pct', 'p3_5pct', 'p4_10pct', 'p5_20pct', 'post_test']
    stage_labels = ['1%', '2%', '5%', '10%', '20%', 'Post']
    xs = np.arange(len(stage_order))
    v_styles = {
        'AT_protected': ('#2ca02c', '-', 'o', 'AT Protected (mặc định)'),
        'AT_unprotected': ('#d9534f', '--', 's', 'AT Unprotected (bỏ kẹp)'),
        'No_AT': ('#6c757d', ':', '^', 'No AT (tắt thích nghi)'),
    }
    for vname, (col, ls, mk, lbl) in v_styles.items():
        if vname not in poison_gradual[ds_p]:
            continue
        recs = [poison_gradual[ds_p][vname]['stages'].get(s, {}).get('recall', 0.0) * 100.0 for s in stage_order]
        ax.plot(xs, recs, color=col, ls=ls, marker=mk, lw=1.8, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels(stage_labels, fontsize=8.5)
    ax.set_title(f'(b) Đầu độc tăng dần ({ds_p}): Recall tấn công', fontsize=9.8, fontweight='bold')
    ax.set_xlabel('Tỷ lệ gói tấn công tiêm vào luồng')
    ax.set_ylabel('Recall (%)')
    ax.set_ylim(0, 105)
    ax.grid(True, ls='--', alpha=0.35)
    ax.legend(fontsize=7.5, loc='lower left')

    # Panel C: Post-poisoning FPR + Real Pi 4 8h cold-start FPR
    ax = axes[2]
    if t4_blind_8h_hourly:
        hrs = [i + 1 for i in range(len(t4_blind_8h_hourly))]
        hfpr = [float(r['fpr']) * 100.0 for r in t4_blind_8h_hourly]
        ax.plot(hrs, hfpr, marker='o', lw=2.0, color='#1f4e79', label='Pi 4 t4_blind_8h Q8_0 (FPR benign)')
        ax.axhline(float(np.mean(hfpr[1:])) if len(hfpr) > 1 else hfpr[0], color='#2ca02c', ls='--', lw=1.3,
                   label=f'TB giờ 2–{len(hfpr)}: {np.mean(hfpr[1:]):.2f}%' if len(hfpr) > 1 else 'TB')
        ax.set_xticks(hrs)
        ax.set_xlabel('Giờ thu trên Raspberry Pi 4')
        ax.set_ylabel('Benign FPR (%)')
        ax.set_title('(c) Ổn định sau khởi động lạnh (Pi 4, 7.67h)', fontsize=9.8, fontweight='bold')
        ax.set_ylim(0, max(10.0, max(hfpr) + 2.0))
        ax.grid(True, ls='--', alpha=0.35)
        ax.legend(fontsize=7.5, loc='upper right')
    else:
        ax.text(0.5, 0.5, 'Chưa có dữ liệu t4_blind_8h', ha='center', va='center')

    fig.suptitle('Hình 5 (T8) — Đường cong FPR khởi động lạnh, đầu độc tăng dần và ổn định 7.67 giờ trên Pi 4', fontsize=11.5, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)


def _write_markdown(report: dict, md_path: Path) -> None:
    lines = [
        '# T8 — Phân tích Ngưỡng thích nghi (AT): Độ nhạy, Đầu độc và Khởi động lạnh',
        '',
        f'- **Thời điểm:** `{report["created_at_utc"]}`',
        '- **Cấu hình:** `V8.5.2+T3` ONNX `int8_ptq_mixed` (`Q8_0 W8A32`, `--ort-threads 1`, `--conformal-eefp --adaptive-behavior`)',
        '- **Lưu ý:** Không chỉnh sửa `config.yaml` hay `runtime/`; tham số được ghi đè tạm trong bộ nhớ từng lượt chạy.',
        '',
        '## 1. T8.1 — Phân tích độ nhạy 5 tham số `TargetReference`',
        '',
        '| Dataset | Tham số | Giá trị | F1 (%) | Precision (%) | Recall (%) | FPR (%) | TP | FP | TN | FN | Ref Updates | Cuts Ratio |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for ds_name, trials in report['sensitivity'].items():
        for k, r in trials.items():
            param, val = k.split('=', 1)
            lines.append(
                f'| `{ds_name}` | `{param}` | `{val}` | {r["f1"]*100:.3f}% | {r["precision"]*100:.3f}% | '
                f'{r["recall"]*100:.3f}% | {r["fpr"]*100:.3f}% | {r["tp"]} | {r["fp"]} | {r["tn"]} | {r["fn"]} | '
                f'{r["ref_updates"]} | {r["cuts_max_ratio_end"]:.3f} |'
            )

    lines.extend([
        '',
        '## 2. T8.2a — Kiểm tra đầu độc tăng dần (1% → 20% + Post-Test)',
        '',
        '| Dataset | Biến thể | Giai đoạn | TP | FP | TN | FN | Recall (%) | FPR (%) | F1 (%) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for ds_name, variants in report['poisoning_gradual'].items():
        for vname, rec in variants.items():
            for st in ('p1_1pct', 'p2_2pct', 'p3_5pct', 'p4_10pct', 'p5_20pct', 'post_test'):
                if st not in rec['stages']:
                    continue
                m = rec['stages'][st]
                lines.append(
                    f'| `{ds_name}` | `{vname}` | `{st}` | {m["tp"]} | {m["fp"]} | {m["tn"]} | {m["fn"]} | '
                    f'{m["recall"]*100:.3f}% | {m["fpr"]*100:.3f}% | {m["f1"]*100:.3f}% |'
                )

    lines.extend([
        '',
        '## 3. T8.2b — Kiểm tra đầu độc ngay trong Warm-up (W1–W6)',
        '',
        '| Dataset | Tỷ lệ tiêm W1–W6 | Biến thể | Overall Recall | Overall FPR | Post-Test Recall | Post-Test FPR | Ref Updates | Rejections |',
        '|---|---|---|---:|---:|---:|---:|---:|---|',
    ])
    for ds_name, rates in report['poisoning_warmup'].items():
        for rk, rec in rates.items():
            om = rec['overall']
            pt = rec['stages'].get('post_test', om)
            lines.append(
                f'| `{ds_name}` | `{rk}` | `{rec["variant"]}` | {om["recall"]*100:.3f}% | {om["fpr"]*100:.3f}% | '
                f'{pt["recall"]*100:.3f}% | {pt["fpr"]*100:.3f}% | {rec["ref_updates"]} | `{rec["rejections"]}` |'
            )

    lines.extend([
        '',
        '## 4. T8.3 — Phân tích Khởi động lạnh (Cold-Start)',
        '',
        '| Dataset | Warm-up Win | Warm-up FP / Benign | Warm-up FPR | Post-Warmup FPR | Stabilize Win | First AT Deploy | Ref Updates |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for ds_name, rec in report['cold_start'].items():
        lines.append(
            f'| `{ds_name}` | {rec["warmup_windows"]} | {rec["warmup_fp"]} / {rec["warmup_benign"]} | '
            f'{rec["warmup_fpr"]*100:.3f}% | {rec["post_warmup_fpr"]*100:.3f}% | '
            f'{rec["stabilize_window"]} | {rec["first_at_deploy_window"]} | {rec["ref_updates"]} |'
        )
    if report.get('t4_blind_8h_hourly_benign'):
        lines.extend([
            '',
            '### Ổn định theo giờ trên phần cứng thật Raspberry Pi 4 (`t4_blind_8h`, `int8_ptq_mixed`)',
            '',
            '| File | Packets | FP | Benign FPR (%) |',
            '|---|---:|---:|---:|',
        ])
        for row in report['t4_blind_8h_hourly_benign']:
            lines.append(f'| `{row["file"]}` | {row["packets"]:,} | {row["fp"]:,} | {row["fpr"]*100:.3f}% |')

    lines.extend([
        '',
        '## 5. Ghi nhận trung thực các trường hợp suy giảm / thất bại',
        '',
    ])
    if report.get('honest_findings'):
        for item in report['honest_findings']:
            lines.append(f'- {item}')
    else:
        lines.append('- Không ghi nhận trường hợp suy giảm bất thường vượt ngưỡng cảnh báo.')

    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=EDGE_ROOT / 'outputs' / 't8_at_analysis')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit-per-file', type=int, default=0, help='Optional limit for smoke/quick test (0 = full dataset)')
    p.add_argument('--quick', action='store_true', help='Fast smoke mode (reduced limits for verify script)')
    args = p.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lim = 15000 if (args.quick and not args.limit_per_file) else int(args.limit_per_file)
    scale = 0.25 if args.quick else 1.0
    t0 = time.perf_counter()

    # T8.1 Sensitivity tasks (13 unique configs x 2 datasets = 26 trials; run baseline once per dataset)
    sens_datasets = ['gothx_v1', 'mqtt_ids2020_260k']
    unique_cfgs = [('baseline', {})]
    seen_sig = {tuple(sorted(DEFAULT_POLICY.items()))}
    param_to_key = {}
    for param, vals in SENSITIVITY_SWEEP.items():
        for v in vals:
            cfg = dict(DEFAULT_POLICY)
            cfg[param] = v
            sig = tuple(sorted(cfg.items()))
            if sig == tuple(sorted(DEFAULT_POLICY.items())):
                param_to_key[f'{param}={v}'] = 'baseline'
            else:
                tname = f'{param}={v}'
                param_to_key[tname] = tname
                if sig not in seen_sig:
                    seen_sig.add(sig)
                    unique_cfgs.append((tname, {param: v}))

    sens_tasks = [(ds, tn, ov, lim) for ds in sens_datasets for tn, ov in unique_cfgs]
    # Also add mqttset baseline for cold-start curve
    sens_tasks.append(('mqttset', 'baseline', {}, lim))
    print(f'[T8.1/T8.3] Running {len(sens_tasks)} sensitivity & cold-start trials (workers={args.workers}, limit_per_file={lim})...', flush=True)

    raw_trials = {}
    if args.workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_worker_sensitivity, sens_tasks):
                raw_trials[(res['dataset'], res['trial'])] = res
                print(f"  [DONE] {res['dataset']} | {res['trial']}: F1={res['f1']*100:.3f}% FPR={res['fpr']*100:.3f}% RefUpd={res['ref_updates']}", flush=True)
    else:
        for task in sens_tasks:
            res = _worker_sensitivity(task)
            raw_trials[(res['dataset'], res['trial'])] = res
            print(f"  [DONE] {res['dataset']} | {res['trial']}: F1={res['f1']*100:.3f}% FPR={res['fpr']*100:.3f}% RefUpd={res['ref_updates']}", flush=True)

    sensitivity = {}
    for ds in sens_datasets:
        sensitivity[ds] = {}
        for param, vals in SENSITIVITY_SWEEP.items():
            for v in vals:
                pk = f'{param}={v}'
                tname = param_to_key[pk]
                rec = dict(raw_trials[(ds, tname)])
                rec.pop('windows_trace', None)
                sensitivity[ds][pk] = rec

    cold_start = {}
    for ds in ('gothx_v1', 'mqttset', 'mqtt_ids2020_260k'):
        cold_start[ds] = raw_trials[(ds, 'baseline')]

    # T8.2 Poisoning stress tests
    if args.quick:
        grad_stages = [
            ('warmup_clean', 6000, 0.0),
            ('p1_1pct', 2000, 0.01),
            ('p2_2pct', 2000, 0.02),
            ('p3_5pct', 2000, 0.05),
            ('p4_10pct', 2000, 0.10),
            ('p5_20pct', 2000, 0.20),
            ('post_test', 3000, 0.50),
        ]
        wu_stages_fn = lambda frac: [
            ('warmup_phase', 4000, frac),
            ('post_benign', 3000, 0.0),
            ('post_test', 3000, 0.50),
        ]
    else:
        grad_stages = [
            ('warmup_clean', 15000, 0.0),
            ('p1_1pct', 5000, 0.01),
            ('p2_2pct', 5000, 0.02),
            ('p3_5pct', 5000, 0.05),
            ('p4_10pct', 5000, 0.10),
            ('p5_20pct', 5000, 0.20),
            ('post_test', 10000, 0.50),
        ]
        wu_stages_fn = lambda frac: [
            ('warmup_phase', 6000, frac),
            ('post_benign', 10000, 0.0),
            ('post_test', 10000, 0.50),
        ]

    variants = [
        ('AT_protected', True, {}),
        ('AT_unprotected', True, {'anchor_floor': 0.0, 'min_contraction': 0.0, 'max_expansion': 10.0, 'validation_tail': 1.0}),
        ('No_AT', False, {}),
    ]
    poison_tasks = []
    for ds in ('gothx_v1', 'mqttset'):
        for vname, adapt, ov in variants:
            poison_tasks.append((ds, 'gradual', vname, adapt, ov, grad_stages, scale))
        for frac in (0.0, 0.05, 0.10, 0.20):
            poison_tasks.append((ds, f'warmup_{int(frac*100)}pct', 'AT_protected', True, {}, wu_stages_fn(frac), scale))

    print(f'[T8.2] Running {len(poison_tasks)} poisoning stress trials...', flush=True)
    poison_gradual = {}
    poison_warmup = {}
    if args.workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_worker_poison, poison_tasks):
                ds = res['dataset']
                if res['test_kind'] == 'gradual':
                    poison_gradual.setdefault(ds, {})[res['variant']] = res
                else:
                    poison_warmup.setdefault(ds, {})[res['test_kind']] = res
                pt = res['stages'].get('post_test', res['overall'])
                print(f"  [POISON] {ds} | {res['test_kind']} | {res['variant']}: post_Rec={pt['recall']*100:.2f}% post_FPR={pt['fpr']*100:.2f}% ref={res['ref_updates']}", flush=True)
    else:
        for task in poison_tasks:
            res = _worker_poison(task)
            ds = res['dataset']
            if res['test_kind'] == 'gradual':
                poison_gradual.setdefault(ds, {})[res['variant']] = res
            else:
                poison_warmup.setdefault(ds, {})[res['test_kind']] = res
            pt = res['stages'].get('post_test', res['overall'])
            print(f"  [POISON] {ds} | {res['test_kind']} | {res['variant']}: post_Rec={pt['recall']*100:.2f}% post_FPR={pt['fpr']*100:.2f}% ref={res['ref_updates']}", flush=True)

    # Load verified Pi 4 8h benign hourly curve
    t4_hourly = []
    if T4_BLIND_8H_JSON.is_file():
        t4_doc = json.loads(T4_BLIND_8H_JSON.read_text(encoding='utf-8'))
        runs_obj = t4_doc.get('runs', [])
        run_q8 = {}
        if isinstance(runs_obj, list):
            for r in runs_obj:
                if r.get('precision_mode') == 'int8_ptq_mixed':
                    run_q8 = r
                    break
        elif isinstance(runs_obj, dict):
            run_q8 = runs_obj.get('int8_ptq_mixed', {})
        for row in run_q8.get('per_file', []):
            if row.get('role') == 'benign':
                t4_hourly.append({
                    'file': row.get('name') or row.get('file', ''),
                    'packets': int(row.get('total_packets', row.get('packets', 0))),
                    'fp': int(row['fp']),
                    'fpr': float(row['fpr']),
                })

    # Honest findings extraction
    honest = []
    for ds in ('gothx_v1', 'mqttset'):
        ap = poison_gradual[ds]['AT_protected']['stages'].get('post_test', {})
        au = poison_gradual[ds]['AT_unprotected']['stages'].get('post_test', {})
        na = poison_gradual[ds]['No_AT']['stages'].get('post_test', {})
        if ap and au and na:
            honest.append(
                f'`{ds}` (đầu độc tăng dần 1%→20%): AT_protected post_test Recall={ap["recall"]*100:.2f}%, FPR={ap["fpr"]*100:.2f}% '
                f'vs AT_unprotected Recall={au["recall"]*100:.2f}%, FPR={au["fpr"]*100:.2f}% '
                f'vs No_AT Recall={na["recall"]*100:.2f}%, FPR={na["fpr"]*100:.2f}%.'
            )
            if ap['recall'] < 0.98:
                honest.append(f'CẢNH BÁO TRUNG THỰC: Trên `{ds}`, AT_protected suy giảm Recall post_test xuống {ap["recall"]*100:.2f}% (<98%) sau đầu độc 20%.')
            if ap['fpr'] > 0.15:
                honest.append(f'CẢNH BÁO TRUNG THỰC: Trên `{ds}`, AT_protected vẫn có FPR post_test={ap["fpr"]*100:.2f}% (>15%) sau pha đầu độc nặng.')
        base_wu = poison_warmup[ds].get('warmup_0pct', {}).get('stages', {}).get('post_test', {})
        for pct in (5, 10, 20):
            wk = poison_warmup[ds].get(f'warmup_{pct}pct', {}).get('stages', {}).get('post_test', {})
            if base_wu and wk and (base_wu['recall'] - wk['recall'] > 0.01 or wk['fpr'] - base_wu['fpr'] > 0.05):
                honest.append(
                    f'Warm-up poisoning `{ds}` {pct}%: post_test Recall đổi từ {base_wu["recall"]*100:.2f}% → {wk["recall"]*100:.2f}%, '
                    f'FPR đổi từ {base_wu["fpr"]*100:.2f}% → {wk["fpr"]*100:.2f}%.'
                )
    for ds in ('gothx_v1', 'mqttset', 'mqtt_ids2020_260k'):
        cs = cold_start[ds]
        if cs['warmup_fpr'] > cs['post_warmup_fpr'] + 0.02:
            honest.append(
                f'Khởi động lạnh `{ds}`: FPR trong W1–W{cs["warmup_windows"]} là {cs["warmup_fpr"]*100:.2f}% '
                f'cao hơn sau warm-up ({cs["post_warmup_fpr"]*100:.2f}%), cần gắn cờ `warming_up`.'
            )

    report = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model': 'V8.5.2+T3 int8_ptq_mixed (Q8_0 W8A32, --conformal-eefp --adaptive-behavior)',
        'default_policy': DEFAULT_POLICY,
        'sweep_spec': SENSITIVITY_SWEEP,
        'limit_per_file': lim,
        'quick_mode': bool(args.quick),
        'total_wall_seconds': round(time.perf_counter() - t0, 2),
        'sensitivity': sensitivity,
        'poisoning_gradual': poison_gradual,
        'poisoning_warmup': poison_warmup,
        'cold_start': cold_start,
        't4_blind_8h_hourly_benign': t4_hourly,
        'honest_findings': honest,
    }

    json_path = out_dir / 'T8_AT_ANALYSIS.json'
    md_path = out_dir / 'T8_AT_ANALYSIS.md'
    sens_png = out_dir / 'T8_SENSITIVITY_CHART.png'
    sens_pdf = out_dir / 'T8_SENSITIVITY_CHART.pdf'
    fig5_png = out_dir / 'T8_FIG5_COLDSTART_POISONING.png'
    fig5_pdf = out_dir / 'T8_FIG5_COLDSTART_POISONING.pdf'

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_markdown(report, md_path)
    plot_sensitivity(sensitivity, sens_png, sens_pdf)
    plot_fig5(cold_start, poison_gradual, t4_hourly, fig5_png, fig5_pdf)
    print(f'[T8 DONE] Saved -> {json_path} ({report["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
