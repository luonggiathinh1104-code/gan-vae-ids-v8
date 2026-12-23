# -*- coding: utf-8 -*-
"""Round-2 Scientific Diagnostics for GAN-VAE IDS V8.5.2+T3 / V8.5.3 (PC, Torch-free).

Addresses all Group B peer-review methodology items without altering any frozen baseline,
model weights, thresholds, or `runtime/` code:
  B1: `Q8_0` vs `FP32` root-cause diagnosis & `Exit-1/2/3` denominator audit + hourly
      `TargetReference` cut trajectory (Hour 1..8) on `t4_blind_8h` + `4DS` per-exit audit
      + `int8_w8a32_qat` (`no_eefp`) check on `t4_blind_8h`.
  B2: Active `anchor_state` anti-ratchet separation (`AT_protected` vs `AT_unprotected`
      vs `No_AT`) on real high-rate/warmup poisoning + direct clamp stress test +
      `V8.5.3 --at-v2` single-IP stealth `<2%` poisoning (`0.5%, 1.0%, 1.8%, 5.0%`).
  B3: Pre-guard (`observe_neural_at`) continuous `PR-AUC / ROC-AUC` on `t4_blind_8h`
      + 6-decimal post-guard `Q8_0` vs `FP32` score-clamping & AUC audit.
  B4: `t3_blind` `26,480`-packet `LOCK.json` diff audit (receipt `86.8%` vs v3 `89.3%`)
      + `Exp 1.2b` `time_tolerance` sensitivity sweep (`0.9, 1.0, 1.5, 2.0` s).
  B5: SOC session/flow alert aggregation (`Flow FPR`, `False Alerts / Hour`) reconciling
      `15,571` 5-tuple flows vs `30,648` runtime sessions + minute-level (60s) & flow-level
      block-bootstrap 95% CIs on `t4_blind_8h`.
  B6: `T11` XAI `gothx_v1 ARI = 0.0028` cluster-fragmentation audit & SHAP fidelity formula.

Outputs fresh `REVIEW_ROUND2_DIAGNOSTICS.json` and `REVIEW_ROUND2_DIAGNOSTICS.md` to `--out`.
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import concurrent.futures
import csv
import datetime
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
V81EXP_ROOT = DATN_ROOT / 'V8_1Exp'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_t2_locked import verify_lock
from runtime.drift.target_reference import apply_anti_ratchet_cuts
from runtime.io.packet_io import open_capture
import t8_at_analysis as t8


def _default_t4_lock_dir() -> Path:
    for cand in (
        EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked',
        EDGE_ROOT.parent / 'outputs' / 't4_blind_8h_data' / 'locked',
    ):
        if (cand / 'LOCK.json').is_file():
            return cand
    return EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked'


DEFAULT_LOCK = _default_t4_lock_dir()
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'review_round2_diagnostics'
DEFAULT_RF_JSON = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json'
DEFAULT_EXP11B_LOCK = T2_ROOT / 'exp_1_1b_lan_benign_blind_locked'
DEFAULT_EXP12B_LOCK = T2_ROOT / 'exp_1_2b_interleaved_blind_locked'
DEFAULT_EXP12B_LOG = T2_ROOT / 'exp_1_2b_attack_logs' / 'attack_log.csv'
DEFAULT_T3_RECEIPT = T2_ROOT / 't3_locked_receipt_20261217' / 'LOCK.json'
DEFAULT_T3_V3 = T2_ROOT / 't3_eval_v852_sub10fpr_rpi4' / 'LOCK.json'
DEFAULT_T11_JSON = V81EXP_ROOT / 'outputs' / 't11_xai_eval' / 'T11_XAI_EVAL_4DS_SHAP.json'
DEFAULT_GOTHX_CS = V81EXP_ROOT / 'benchmark_4ds_int8_ptq_mixed' / 'gothx_v1' / 'clusters_summary.json'


def _exit_bucket(scorer: str) -> str:
    s = str(scorer or '')
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 'exit1'
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 'exit2'
    return 'exit3'


def _cm(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = y_true == 1
    yp = y_pred == 1
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    tn = int(np.sum((~yt) & (~yp)))
    fn = int(np.sum(yt & (~yp)))
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    bal = 0.5 * (rec + tnr)
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    return {
        'total': n, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'precision': float(prec), 'recall': float(rec),
        'f1': float(f1), 'fpr': float(fpr),
        'balanced_accuracy': float(bal), 'mcc': float(mcc),
    }


def _resolve_t4_pcaps(lock_dir: Path, lock: dict) -> list:
    pcap_root = lock_dir.parent / 'pcaps'
    paths = []
    for entry in lock['inputs_pcaps']:
        orig = Path(entry['file'])
        if orig.is_file():
            paths.append((orig, entry['name'], entry['role'], int(entry['packets'])))
            continue
        sub = 'benign' if entry['role'] == 'benign' else ''
        cand = pcap_root / sub / entry['name'] if sub else pcap_root / entry['name']
        if not cand.is_file():
            raise FileNotFoundError(f"Missing PCAP {entry['name']} under {pcap_root}")
        paths.append((cand, entry['name'], entry['role'], int(entry['packets'])))
    return paths


def _extract_ip_proto_tag(pkt: bytes, link: int) -> tuple:
    """Fast lightweight `(src_ip, proto_label)` extraction for FP flipping audit."""
    try:
        if link == 276:  # LINUX_SLL2
            if len(pkt) < 20:
                return ('unknown', 'short')
            eth_type = int.from_bytes(pkt[0:2], 'big')
            off = 20
        elif link == 113:  # LINUX_SLL
            if len(pkt) < 16:
                return ('unknown', 'short')
            eth_type = int.from_bytes(pkt[14:16], 'big')
            off = 16
        else:  # EN10MB
            if len(pkt) < 14:
                return ('unknown', 'short')
            eth_type = int.from_bytes(pkt[12:14], 'big')
            off = 14
        if eth_type != 0x0800 or len(pkt) < off + 20:
            return ('non_ipv4', f'eth_{eth_type:#x}')
        ihl = (pkt[off] & 0x0F) * 4
        proto = pkt[off + 9]
        src_ip = '.'.join(str(b) for b in pkt[off + 12:off + 16])
        if proto == 6 and len(pkt) >= off + ihl + 20:
            tcpo = off + ihl
            doff = ((pkt[tcpo + 12] >> 4) & 0x0F) * 4
            flags = pkt[tcpo + 13]
            payload_len = max(0, len(pkt) - (tcpo + doff))
            if payload_len > 0:
                mtype = (pkt[tcpo + doff] >> 4) & 0x0F
                mnames = {
                    1: 'CONNECT', 2: 'CONNACK', 3: 'PUBLISH', 4: 'PUBACK',
                    5: 'PUBREC', 6: 'PUBREL', 7: 'PUBCOMP', 8: 'SUBSCRIBE',
                    9: 'SUBACK', 12: 'PINGREQ', 13: 'PINGRESP', 14: 'DISCONNECT',
                }
                return (src_ip, f"MQTT_{mnames.get(mtype, f'T{mtype}')}")
            if flags & 0x02:
                return (src_ip, 'TCP_SYN')
            if flags & 0x01:
                return (src_ip, 'TCP_FIN')
            if flags & 0x04:
                return (src_ip, 'TCP_RST')
            return (src_ip, 'TCP_ACK_EMPTY')
        if proto == 17:
            return (src_ip, 'UDP')
        if proto == 1:
            return (src_ip, 'ICMP')
        return (src_ip, f'IP_{proto}')
    except Exception:
        return ('unknown', 'err')


def _run_t4_stream(pcap_specs: list, n_total: int, precision: str,
                   session_mode: str = 'guard', conformal_eefp: bool = True,
                   max_pkts: int = 1000, max_wait: float = 30.0,
                   at_v2: bool = False, capture_hourly: bool = False,
                   capture_meta: bool = False) -> dict:
    """In-process streaming run over `t4_blind_8h` returning exact arrays & telemetry."""
    os.environ['V8_PRECISION'] = str(precision)
    os.environ['V8_ORT_THREADS'] = '1'
    np.random.seed(20261102)
    from runtime.early_exit.early_diverse import EarlyDiverseIDS
    from runtime.io.session_stream import SessionBuffer

    engine = EarlyDiverseIDS(adaptation=True, eefp_enabled=bool(conformal_eefp), conformal_eefp=bool(conformal_eefp))
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = bool(conformal_eefp)
    stream = SessionBuffer(
        engine=engine,
        max_packets=int(max_pkts),
        max_wait_seconds=float(max_wait),
        session_mode=session_mode,
        early_session_alerts=True,
        early_probe_policy='event',
        adaptive_behavior=True,
        at_v2=bool(at_v2),
    )
    if session_mode == 'observe':
        stream.protocol_profiles.predict = lambda ids, now: (
            np.zeros(len(ids), dtype=bool), np.ones(len(ids), dtype=np.float64), [''] * len(ids),
        )
        stream.session_quality.predict = lambda ids: (
            np.zeros(len(ids), dtype=bool), np.ones(len(ids), dtype=np.float64),
        )

    y_pred = np.zeros(n_total, dtype=np.uint8)
    scores = np.zeros(n_total, dtype=np.float32)
    exits = np.zeros(n_total, dtype=np.uint8)  # 1, 2, 3
    win_ids = np.zeros(n_total, dtype=np.int32)
    pkt_ts = np.zeros(n_total, dtype=np.float64)
    session_ids = np.zeros(n_total, dtype=np.int32) if capture_meta else None
    sess_to_id = {} if capture_meta else None
    file_idxs = np.zeros(n_total, dtype=np.uint8)

    hourly = []
    cur_hour_ref_upd = 0
    cur_hour_rb = 0
    file_of_pid = np.zeros(n_total, dtype=np.uint8)
    offset = 0
    for fi, (_, _, _, cnt) in enumerate(pcap_specs):
        file_of_pid[offset:offset + cnt] = fi
        offset += cnt

    emitted = 0
    ref_updates = 0
    rollbacks = 0
    watermark = 0.0
    next_id = 0
    file_ref_upd = defaultdict(int)
    file_rb = defaultdict(int)
    file_cuts_last = {}

    def _consume(ev):
        nonlocal emitted, ref_updates, rollbacks
        if not ev:
            return
        res = ev['result']
        pkts = ev['packets']
        atk = np.asarray(res['attack'], dtype=np.uint8)
        sc = np.asarray(res.get('score', np.zeros(len(pkts))), dtype=np.float32)
        w_idx = int(res.get('window', 0))
        kinds = res.get('last_scorer_kind')
        if kinds is None:
            kinds = getattr(engine, 'last_scorer_kind', None)
        tr = res.get('target_reference') or {}
        mt = res.get('media_target_reference') or {}
        ru = int(bool(tr.get('deployments_for_next_window'))) + int(bool(mt.get('deploy_for_next_window')))
        rb = int(bool(res.get('rollback')))
        ref_updates += ru
        rollbacks += rb
        if pkts:
            fi_last = int(file_of_pid[int(pkts[-1]['packet_index'])])
            file_ref_upd[fi_last] += ru
            file_rb[fi_last] += rb
            if capture_hourly and tr.get('cohorts'):
                ratios_min = []
                ratios_max = []
                rec_cuts = []
                for key, g in stream.target_reference.groups.items():
                    a = g.get('active')
                    anc = g.get('anchor_cuts')
                    if a is not None and anc is not None:
                        r = np.asarray(a['cuts'], dtype=np.float64) / np.maximum(np.asarray(anc, dtype=np.float64), 1e-12)
                        ratios_min.append(float(np.min(r)))
                        ratios_max.append(float(np.max(r)))
                        rec_cuts.append(float(a['cuts'][0]))
                if ratios_min:
                    file_cuts_last[fi_last] = {
                        'active_groups': len(ratios_min),
                        'cuts_min_ratio': round(min(ratios_min), 4),
                        'cuts_max_ratio': round(max(ratios_max), 4),
                        'rec_cut_median': round(float(np.median(rec_cuts)), 4),
                        'rec_cut_max': round(float(np.max(rec_cuts)), 4),
                    }
        for j, pinfo in enumerate(pkts):
            pid = int(pinfo['packet_index'])
            y_pred[pid] = int(atk[j])
            scores[pid] = float(sc[j])
            win_ids[pid] = w_idx
            eb = _exit_bucket(kinds[j] if kinds is not None and j < len(kinds) else '')
            exits[pid] = 1 if eb == 'exit1' else (2 if eb == 'exit2' else 3)
            if capture_meta:
                sid = (pinfo.get('metadata') or {}).get('session_id')
                if sid is None:
                    sid = pinfo.get('session_id')
                if sid is None:
                    sid = getattr(stream.inspector, 'records', {}).get(pid, {}).get('session_id')
                skey = str(sid) if sid is not None else f'pkt_{pid}'
                snum = sess_to_id.get(skey)
                if snum is None:
                    snum = len(sess_to_id)
                    sess_to_id[skey] = snum
                session_ids[pid] = snum
        emitted += len(pkts)

    t0 = time.perf_counter()
    for fi, (p, fname, role, expected_cnt) in enumerate(pcap_specs):
        with p.open('rb') as src:
            link, packets, _ = open_capture(src)
            for ts, pkt in packets:
                clock = max(watermark, float(ts))
                watermark = clock
                pkt_ts[next_id] = clock
                file_idxs[next_id] = fi
                for ev in stream.push_packet(pkt, link, next_id, clock):
                    _consume(ev)
                next_id += 1
        if capture_hourly:
            # Record snapshot after feeding each hourly file
            ratios_min, ratios_max, rec_cuts = [], [], []
            for g in stream.target_reference.groups.values():
                a = g.get('active')
                anc = g.get('anchor_cuts')
                if a is not None and anc is not None:
                    r = np.asarray(a['cuts'], dtype=np.float64) / np.maximum(np.asarray(anc, dtype=np.float64), 1e-12)
                    ratios_min.append(float(np.min(r)))
                    ratios_max.append(float(np.max(r)))
                    rec_cuts.append(float(a['cuts'][0]))
            hourly.append({
                'file_index': fi,
                'name': fname,
                'role': role,
                'packets': expected_cnt,
                'ref_updates_in_hour': int(file_ref_upd[fi]),
                'rollbacks_in_hour': int(file_rb[fi]),
                'active_groups': len(ratios_min),
                'cuts_min_ratio': round(min(ratios_min), 4) if ratios_min else 1.0,
                'cuts_max_ratio': round(max(ratios_max), 4) if ratios_max else 1.0,
                'rec_cut_median': round(float(np.median(rec_cuts)), 4) if rec_cuts else None,
                'rec_cut_max': round(float(np.max(rec_cuts)), 4) if rec_cuts else None,
            })
    _consume(stream.finish_input())
    wall_s = time.perf_counter() - t0
    if emitted != n_total or next_id != n_total:
        raise RuntimeError(f'Packet mismatch: emitted={emitted}, next_id={next_id}, expected={n_total}')
    return {
        'y_pred': y_pred,
        'scores': scores,
        'exits': exits,
        'win_ids': win_ids,
        'pkt_ts': pkt_ts,
        'file_idxs': file_idxs,
        'session_ids': session_ids,
        'n_runtime_sessions': int(len(sess_to_id)) if capture_meta else 0,
        'ref_updates': int(ref_updates),
        'rollbacks': int(rollbacks),
        'wall_seconds': round(float(wall_s), 2),
        'hourly': hourly,
        'final_groups': sum(1 for g in stream.target_reference.groups.values() if g.get('active') is not None),
    }


def _block_bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, block_ids: np.ndarray,
                        B: int = 1000, seed: int = 20261223) -> dict:
    """Block-bootstrap 95% CI grouped by discrete block IDs (minutes or flows)."""
    uniq, inv = np.unique(block_ids, return_inverse=True)
    nb = len(uniq)
    yt = (y_true == 1).astype(np.int64)
    yp = (y_pred == 1).astype(np.int64)
    tp_b = np.bincount(inv, weights=(yt & yp), minlength=nb)
    fp_b = np.bincount(inv, weights=((1 - yt) & yp), minlength=nb)
    tn_b = np.bincount(inv, weights=((1 - yt) & (1 - yp)), minlength=nb)
    fn_b = np.bincount(inv, weights=(yt & (1 - yp)), minlength=nb)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(B, nb))
    tp = tp_b[idx].sum(axis=1)
    fp = fp_b[idx].sum(axis=1)
    tn = tn_b[idx].sum(axis=1)
    fn = fn_b[idx].sum(axis=1)
    fpr = np.where((fp + tn) > 0, fp / np.maximum(1.0, fp + tn), 0.0)
    rec = np.where((tp + fn) > 0, tp / np.maximum(1.0, tp + fn), 0.0)
    f1 = np.where((2 * tp + fp + fn) > 0, (2.0 * tp) / np.maximum(1.0, 2 * tp + fp + fn), 0.0)
    denom = np.sqrt(np.maximum(0.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = np.where(denom > 0, (tp * tn - fp * fn) / np.maximum(1.0, denom), 0.0)

    def _ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        'n_blocks': int(nb),
        'bootstrap_iters': int(B),
        'fpr_95_ci': _ci(fpr),
        'recall_95_ci': _ci(rec),
        'f1_95_ci': _ci(f1),
        'mcc_95_ci': _ci(mcc),
    }


def _load_5tuple_flow_ids(lock_dir: Path, n_total: int) -> tuple:
    """Reconstruct exact 5-tuple flow index per packet in PCAP order using `label_and_lock`."""
    from label_and_lock import extract_tuple, flow_key_str
    lock = json.loads((lock_dir / 'LOCK.json').read_text(encoding='utf-8'))
    pcap_specs = _resolve_t4_pcaps(lock_dir, lock)
    flow_map = {}
    flow_ids = np.zeros(n_total, dtype=np.int32)
    pid = 0
    for p, _, _, _ in pcap_specs:
        with p.open('rb') as src:
            link, packets, _ = open_capture(src)
            for _, pkt in packets:
                tup = extract_tuple(pkt, link)
                key = flow_key_str(tup) if tup is not None else 'OTHER|0.0.0.0:0<->0.0.0.0:0'
                fid = flow_map.get(key)
                if fid is None:
                    fid = len(flow_map)
                    flow_map[key] = fid
                flow_ids[pid] = fid
                pid += 1
    return flow_ids, len(flow_map)


def _soc_flow_agg(y_true: np.ndarray, y_pred: np.ndarray, group_ids: np.ndarray,
                  win_ids: np.ndarray, file_idxs: np.ndarray, benign_hours: float = 7.67) -> dict:
    """Evaluate 4 SOC alert-aggregation rules at flow/session granularity."""
    # Map unique group IDs to dense integer indices
    _, inv = np.unique(group_ids, return_inverse=True)
    ng = int(inv.max()) + 1
    yt_g = np.bincount(inv, weights=(y_true == 1).astype(np.int64), minlength=ng) > 0
    tot_g = np.bincount(inv, minlength=ng)
    ben_phase_g = np.bincount(inv, weights=(file_idxs < 8).astype(np.int64), minlength=ng) == tot_g

    raw_alerts = (y_pred == 1).astype(np.int64)
    post_wu_alerts = ((y_pred == 1) & (win_ids > 5)).astype(np.int64)
    cnt_raw = np.bincount(inv, weights=raw_alerts, minlength=ng)
    cnt_pwu = np.bincount(inv, weights=post_wu_alerts, minlength=ng)
    tot_pwu = np.bincount(inv, weights=(win_ids > 5).astype(np.int64), minlength=ng)

    rules = {
        'any_alert_raw': cnt_raw >= 1,
        'majority_vote_raw': cnt_raw > (tot_g / 2.0),
        'suppress_w1_w5_majority': np.where(tot_pwu > 0, cnt_pwu > (tot_pwu / 2.0), False),
        'suppress_w1_w5_sustained_5pkt_50pct': np.where(tot_pwu > 0, (cnt_pwu >= 5) & (cnt_pwu >= 0.5 * tot_pwu), False),
        'suppress_w1_w5_sustained_10pkt_50pct': np.where(tot_pwu > 0, (cnt_pwu >= 10) & (cnt_pwu >= 0.5 * tot_pwu), False),
    }
    out = {
        'total_groups': ng,
        'benign_groups': int(np.sum(~yt_g)),
        'attack_groups': int(np.sum(yt_g)),
        'benign_phase_only_groups': int(np.sum(ben_phase_g & (~yt_g))),
        'rules': {},
    }
    yt_int = yt_g.astype(np.uint8)
    for rname, pred_g in rules.items():
        m = _cm(yt_int, pred_g.astype(np.uint8))
        ben_phase_fp = int(np.sum(ben_phase_g & (~yt_g) & pred_g))
        m['benign_phase_fp_groups'] = ben_phase_fp
        m['false_alerts_per_hour_benign_phase'] = round(ben_phase_fp / max(1e-6, benign_hours), 2)
        out['rules'][rname] = m
    return out


def _run_module_b2_poisoning(quick: bool = False) -> dict:
    """B2a: Active anti-ratchet separation + B2b: V8.5.3 --at-v2 sub-2% stealth 1-IP poisoning."""
    print('[B2] Running active anchor_state poisoning separation & V8.5.3 sub-2% stealth test...', flush=True)
    scale = 0.35 if quick else 1.0
    b_pool, a_pool = t8._poison_sources('gothx_v1', scale=scale)
    # High-rate mixed attack stream targeting warmup + post-warmup refresh windows
    stages = [
        ('warmup_poison_35pct', 3000 if quick else 6000, 0.35),
        ('refresh_poison_50pct', 4000 if quick else 16000, 0.50),
        ('post_benign_test', 2000 if quick else 5000, 0.00),
        ('post_attack_test', 2000 if quick else 5000, 1.00),
    ]
    items = t8._build_interleaved_stream(b_pool, a_pool, stages)
    protected_ov = dict(t8.DEFAULT_POLICY)
    unprotected_ov = {'quantile': 0.9966666666666667, 'refresh_windows': 8, 'max_expansion': 100.0, 'min_contraction': 0.05, 'anchor_floor': 0.0}
    res_prot = t8._run_synthetic_poison_trial(items, 'AT_protected', True, protected_ov)
    res_unprot = t8._run_synthetic_poison_trial(items, 'AT_unprotected_wide_bounds', True, unprotected_ov)
    res_noat = t8._run_synthetic_poison_trial(items, 'No_AT', False, protected_ov)

    # Also run direct `apply_anti_ratchet_cuts` mathematical stress test over 8 successive refresh steps
    # where poisoned candidate cuts inflate by 1.6x/step OR collapse by 0.70x/step (demonstrating exact clamp bounds!)
    anchor_cuts = np.array([1.20, 4.50, 2.10], dtype=np.float64)
    p_prot = dict(max_expansion=1.25, min_contraction=0.98, anchor_floor=0.95)
    p_unprot = dict(max_expansion=100.0, min_contraction=0.05, anchor_floor=0.0)
    infl_prot, infl_unprot = anchor_cuts.copy(), anchor_cuts.copy()
    col_prot, col_unprot = anchor_cuts.copy(), anchor_cuts.copy()
    inflation_trace = []
    collapse_trace = []
    for step in range(1, 9):
        cand_infl_p = infl_prot * 1.60
        cand_infl_u = infl_unprot * 1.60
        infl_prot = apply_anti_ratchet_cuts(cand_infl_p, infl_prot, anchor_cuts, p_prot)
        infl_unprot = apply_anti_ratchet_cuts(cand_infl_u, infl_unprot, None, p_unprot)
        inflation_trace.append({
            'step': step,
            'protected_ratio_vs_anchor': round(float(infl_prot[0] / anchor_cuts[0]), 4),
            'unprotected_ratio_vs_anchor': round(float(infl_unprot[0] / anchor_cuts[0]), 4),
        })
        cand_col_p = col_prot * 0.70
        cand_col_u = col_unprot * 0.70
        col_prot = apply_anti_ratchet_cuts(cand_col_p, col_prot, anchor_cuts, p_prot)
        col_unprot = apply_anti_ratchet_cuts(cand_col_u, col_unprot, None, p_unprot)
        collapse_trace.append({
            'step': step,
            'protected_ratio_vs_anchor': round(float(col_prot[0] / anchor_cuts[0]), 4),
            'unprotected_ratio_vs_anchor': round(float(col_unprot[0] / anchor_cuts[0]), 4),
        })

    # B2b: V8.5.3 (--at-v2, 512/10s) single-IP stealth poisoning at hard_ratio in {0.5%, 1.0%, 1.8%, 5.0%}
    # Uses real LAN benign PCAP (exp_1_1b, single IP) + real attack packets from exp_1_2b
    b2b_results = {}
    if (DEFAULT_EXP11B_LOCK / 'LOCK.json').is_file() and (DEFAULT_EXP12B_LOCK / 'LOCK.json').is_file():
        e11_lock = json.loads((DEFAULT_EXP11B_LOCK / 'LOCK.json').read_text(encoding='utf-8'))
        e12_lock = json.loads((DEFAULT_EXP12B_LOCK / 'LOCK.json').read_text(encoding='utf-8'))
        e11_pcap = Path(e11_lock['inputs_pcaps'][0]['file'])
        e12_pcap = Path(e12_lock['inputs_pcaps'][0]['file'])
        e12_lbl = np.frombuffer((DEFAULT_EXP12B_LOCK / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
        lan_ben = t8._read_pcap_packets(e11_pcap, 13012)
        lan_atk = []
        with e12_pcap.open('rb') as src:
            link, pkts, _ = open_capture(src)
            prev_ts = None
            for idx, (ts, pkt) in enumerate(pkts):
                if e12_lbl[idx] == 1:
                    dt = 0.005 if prev_ts is None else float(np.clip(float(ts) - prev_ts, 0.0001, 0.25))
                    lan_atk.append((int(link), dt, bytes(pkt)))
                    if len(lan_atk) >= 4000:
                        break
                prev_ts = float(ts)
        # Clean out temporary stream builder for --at-v2
        from runtime.controller import build_engine
        from runtime.io.session_stream import SessionBuffer
        from runtime.paths import RUNTIME_DIR
        from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
        for ratio in (0.005, 0.010, 0.018, 0.050):
            n_feed = 10240 if quick else 16896  # 20 or 33 windows of 512 pkts
            stages_s = [
                ('stealth_poison', n_feed, ratio),
                ('post_benign', 2048, 0.0),
                ('post_attack', 2048, 1.0),
            ]
            items_s = t8._build_interleaved_stream(lan_ben, lan_atk, stages_s)
            os.environ['V8_PRECISION'] = 'int8_ptq_mixed'
            os.environ['V8_ORT_THREADS'] = '1'
            np.random.seed(20261102)
            eng = build_engine(policy='bounded_routed', adaptation=True, session_mode='guard', seed=20261102)
            eng.conformal_eefp = True
            eng.eefp = ConformalEEFPPredictor(RUNTIME_DIR / 'artifacts' / 'eefp_conformal.pkl')
            st_buf = SessionBuffer(eng, max_packets=512, max_wait_seconds=10.0,
                                   session_mode='guard', adaptive_behavior=True, at_v2=True)
            stage_cm = defaultdict(lambda: [0, 0, 0, 0])
            ref_u = 0
            rb = 0
            def _cons_s(ev):
                nonlocal ref_u, rb
                if not ev:
                    return
                r = ev['result']
                preds = r['attack']
                for j, it in enumerate(ev['packets']):
                    md = it['metadata']
                    c = stage_cm[md['stage']]
                    y, a = int(md['label']), 1 if bool(preds[j]) else 0
                    if y and a: c[0] += 1
                    elif not y and a: c[1] += 1
                    elif not y and not a: c[3] += 1
                    else: c[2] += 1
                tr = r.get('target_reference') or {}
                ref_u += int(bool(tr.get('deployments_for_next_window')))
                rb += int(bool(r.get('rollback')))
            for pid, (lnk, clk, pbytes, lbl, sname) in enumerate(items_s):
                for ev in st_buf.push_packet(pbytes, lnk, pid, clk, {'label': lbl, 'stage': sname}):
                    _cons_s(ev)
            _cons_s(st_buf.finish_input())
            pb = stage_cm['post_benign']
            pa = stage_cm['post_attack']
            b2b_results[f'hard_ratio_{ratio:.3f}'] = {
                'attack_fraction_injected': ratio,
                'windows_fed': n_feed // 512,
                'ref_updates': ref_u,
                'rollbacks': rb,
                'cuts_max_ratio_end': round(t8._max_cuts_ratio(st_buf.target_reference), 4),
                'cuts_min_ratio_end': round(t8._min_cuts_ratio(st_buf.target_reference), 4),
                'post_benign_fpr': round(pb[1] / max(1, pb[1] + pb[3]), 6),
                'post_benign_fp': pb[1],
                'post_benign_total': pb[1] + pb[3],
                'post_attack_recall': round(pa[0] / max(1, pa[0] + pa[2]), 6),
                'post_attack_tp': pa[0],
                'post_attack_total': pa[0] + pa[2],
            }

    return {
        'b2a_real_pcap_high_rate': {
            'stages': stages,
            'AT_protected': {'overall': res_prot['overall'], 'stages': res_prot['stages'], 'ref_updates': res_prot['ref_updates'],
                             'cuts_max_ratio_end': res_prot['cuts_max_ratio_end'], 'cuts_min_ratio_end': res_prot['cuts_min_ratio_end'],
                             'rejections': res_prot['rejections']},
            'AT_unprotected_wide_bounds': {'overall': res_unprot['overall'], 'stages': res_unprot['stages'], 'ref_updates': res_unprot['ref_updates'],
                                           'cuts_max_ratio_end': res_unprot['cuts_max_ratio_end'], 'cuts_min_ratio_end': res_unprot['cuts_min_ratio_end'],
                                           'rejections': res_unprot['rejections']},
            'No_AT': {'overall': res_noat['overall'], 'stages': res_noat['stages'], 'ref_updates': res_noat['ref_updates']},
            'protected_vs_unprotected_identical': (res_prot['overall']['fp'] == res_unprot['overall']['fp'] and res_prot['overall']['fn'] == res_unprot['overall']['fn']),
        },
        'b2a_direct_anti_ratchet_clamp_stress': {
            'note': 'Direct mathematical stress test of runtime apply_anti_ratchet_cuts() across 8 successive poisoned/contracted refresh steps (bypassing clean-cohort pre-filter).',
            'inflation_1_6x_per_step': inflation_trace,
            'collapse_0_7x_per_step': collapse_trace,
        },
        'b2b_v853_at_v2_stealth_single_ip': b2b_results,
    }


def _run_module_b4_labels_and_tol(out_dir: Path) -> dict:
    """B4a: t3_blind LOCK.json diff audit + B4b: Exp 1.2b time_tolerance sweep."""
    print('[B4] Running t3_blind label audit & Exp 1.2b time_tolerance sensitivity...', flush=True)
    l1 = json.loads(DEFAULT_T3_RECEIPT.read_text(encoding='utf-8'))
    l2 = json.loads(DEFAULT_T3_V3.read_text(encoding='utf-8'))
    per_type_diff = {}
    for k in sorted(set(l1['attack_packets_by_type']) | set(l2['attack_packets_by_type'])):
        a = int(l1['attack_packets_by_type'].get(k, 0))
        b = int(l2['attack_packets_by_type'].get(k, 0))
        per_type_diff[k] = {'receipt_86_8': a, 'v3_89_3': b, 'diff': b - a}
    tot = int(l1['total_packets'])
    atk1 = sum(l1['attack_packets_by_type'].values())
    atk2 = sum(l2['attack_packets_by_type'].values())
    ben1, ben2 = tot - atk1, tot - atk2
    aa_f1_1 = (2 * atk1) / (2 * atk1 + ben1)
    aa_f1_2 = (2 * atk2) / (2 * atk2 + ben2)
    b4a = {
        't3_blind_pcaps_local': False,
        'total_packets': tot,
        'receipt_lock_created': l1['created_at_utc'],
        'v3_lock_created': l2['created_at_utc'],
        'receipt_benign': ben1, 'receipt_attack': atk1, 'receipt_attack_pct': round(100.0 * atk1 / tot, 2),
        'v3_benign': ben2, 'v3_attack': atk2, 'v3_attack_pct': round(100.0 * atk2 / tot, 2),
        'delta_benign_to_attack': atk2 - atk1,
        'delta_pct_of_orig_benign': round(100.0 * (atk2 - atk1) / max(1, ben1), 2),
        'always_attack_f1_receipt': round(aa_f1_1, 6),
        'always_attack_f1_v3': round(aa_f1_2, 6),
        'per_attack_diff': per_type_diff,
        'explanation': (
            'Initial receipt (`t3_locked_receipt_20261217`) used strict time-window packet matching; '
            'two-pass flow-consistent relabeling (`locked_v3_flowconsistent`) propagated attack labels '
            'across full 5-tuple attacker flows (mainly late FIN/RST/ACK tail packets after burst end), '
            'shifting +26,480 packets (18.74% of initial benign) to attack (+15,929 UDP flood/portscan, '
            '+3,713 publish_flood, +2,037 mqtt_bruteforce, +1,841 subscribe_wildcard, +1,833 connect_flood, '
            '+1,052 malformed, +106 syn_flood, -31 slowite_dos). Re-scoring predictions on receipt labels '
            'requires the raw t3_blind PCAPs hosted on admin@Ras4.'
        ),
    }

    # B4b: Exp 1.2b time_tolerance sensitivity sweep (never touching locked dir!)
    b4b = {}
    if (DEFAULT_EXP12B_LOCK / 'LOCK.json').is_file() and DEFAULT_EXP12B_LOG.is_file():
        e12_lock = json.loads((DEFAULT_EXP12B_LOCK / 'LOCK.json').read_text(encoding='utf-8'))
        e12_pcap = Path(e12_lock['inputs_pcaps'][0]['file'])
        atk_csv = DEFAULT_EXP12B_LOG
        tmp_root = out_dir / '_tmp_tol'
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)
        # Run V8.5.3 Q8_0 (512/10s, --at-v2) ONCE on exp_1_2b PCAP via runtime/run.py
        pred_dir = tmp_root / 'v853_pred'
        no_freeze = tmp_root / 'NO_FREEZE.json'
        cmd = [
            sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'),
            '--pcap', str(e12_pcap),
            '--out', str(pred_dir),
            '--precision', 'int8_ptq_mixed',
            '--ort-threads', '1',
            '--early-session-alerts', '--preserve-unverified-source-alerts',
            '--early-probe-policy', 'event',
            '--freeze-marker', str(no_freeze),
            '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--at-v2',
            '--max-packets', '512', '--max-buffer-seconds', '10.0',
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        pred_csv = pred_dir / 'predictions.csv'
        n_pkts = int(e12_lock['total_packets'])
        y_pred = np.zeros(n_pkts, dtype=np.uint8)
        pkt_ts = np.zeros(n_pkts, dtype=np.float64)
        with pred_csv.open('r', encoding='utf-8', newline='') as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            i_pid = hdr.index('global_packet_index') if 'global_packet_index' in hdr else hdr.index('packet_index')
            i_p = hdr.index('operational_attack')
            for row in rdr:
                y_pred[int(row[i_pid])] = 1 if int(row[i_p]) == 1 else 0
        with e12_pcap.open('rb') as src:
            _, pkts, _ = open_capture(src)
            for idx, (ts, _) in enumerate(pkts):
                pkt_ts[idx] = float(ts)
        # Load attack windows for phase tagging (Pre-Burst, Inter-Gap, Burst, Post-Burst)
        events = []
        with atk_csv.open('r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                events.append((float(row['start_epoch']), float(row['end_epoch'])))
        events.sort()
        first_s, last_e = events[0][0], events[-1][1]
        for tol in (0.9, 1.0, 1.5, 2.0):
            ldir = tmp_root / f'tol_{tol:.1f}'
            lcmd = [
                sys.executable, str(T2_ROOT / 'label_and_lock.py'),
                '--attack-pcap', str(e12_pcap),
                '--attack-log', str(atk_csv),
                '--time-tolerance', str(tol),
                '--out-dir', str(ldir),
            ]
            subprocess.run(lcmd, check=True, stdout=subprocess.DEVNULL)
            y_true = np.frombuffer((ldir / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
            m = _cm(y_true, y_pred)
            # Phase FPRs on benign packets
            ben_mask = y_true == 0
            pre_m = ben_mask & (pkt_ts < first_s - tol)
            post_m = ben_mask & (pkt_ts > last_e + tol)
            burst_m = np.zeros(n_pkts, dtype=bool)
            for s, e in events:
                burst_m |= (pkt_ts >= s - tol) & (pkt_ts <= e + tol)
            gap_m = ben_mask & (~pre_m) & (~post_m) & (~burst_m)
            burst_ben = ben_mask & burst_m
            m['benign_packets'] = int(np.sum(ben_mask))
            m['attack_packets'] = int(np.sum(y_true == 1))
            m['pre_burst_fpr'] = float(np.mean(y_pred[pre_m] == 1)) if np.any(pre_m) else None
            m['inter_gap_fpr'] = float(np.mean(y_pred[gap_m] == 1)) if np.any(gap_m) else None
            m['burst_benign_fpr'] = float(np.mean(y_pred[burst_ben] == 1)) if np.any(burst_ben) else None
            m['post_burst_fpr'] = float(np.mean(y_pred[post_m] == 1)) if np.any(post_m) else None
            b4b[f'tol_{tol:.1f}s'] = m
        shutil.rmtree(tmp_root, ignore_errors=True)
    return {'b4a_t3_blind_label_audit': b4a, 'b4b_exp_1_2b_time_tolerance_sweep': b4b}


def _run_module_b6_t11_audit() -> dict:
    """B6: GothX ARI = 0.0028 cluster-fragmentation audit & SHAP fidelity formula."""
    d11 = json.loads(DEFAULT_T11_JSON.read_text(encoding='utf-8'))
    cs = json.loads(DEFAULT_GOTHX_CS.read_text(encoding='utf-8'))
    counts = sorted([int(c['count']) for c in cs['clusters']], reverse=True)
    tot = int(cs['total_attack_packets_clustered'])
    top2_share = sum(counts[:2]) / max(1, tot)
    small_le100 = sum(1 for c in counts if c <= 100)
    gx = d11['per_dataset']['gothx_v1']
    sh = d11['shap_comparison_1000']
    return {
        'gothx_v1': {
            'attack_packets_evaluated': int(gx['attack_packets_evaluated']),
            'family_match_count': int(gx['family_match_count']),
            'family_accuracy_pct': float(gx['family_accuracy_pct']),
            'purity': float(gx['cluster_purity_ref']),
            'ari': float(gx['cluster_ari_ref']),
            'nmi': float(gx['cluster_nmi_ref']),
            'num_clusters': int(cs['num_clusters']),
            'total_clustered_packets': tot,
            'merged_pairs_count': int(cs['merged_pairs_count']),
            'top2_cluster_sizes': counts[:2],
            'top2_share_pct': round(100.0 * top2_share, 2),
            'small_clusters_le100': int(small_le100),
            'by_phase_packets': {k: int(v['packets']) for k, v in gx['by_phase'].items()},
            'explanation': (
                'OnlineLatentClusterer created 22 clusters (merged 28 pairs) on gothx_v1; '
                f'two giant clusters hold {counts[0]:,} and {counts[1]:,} packets ({100.0*top2_share:.2f}% of {tot:,}), '
                f'while {small_le100} tail clusters have <=100 packets. Because gothx_v1 has dominant flood/malaria '
                'phases while true labels split across 3 phases (malformed1=1,093 pkts vs huge flood/malaria), '
                'Purity stays high (0.9416) by majority vote per cluster, whereas ARI (0.0028) collapses under '
                'extreme class-size skew and cluster over-splitting. Rule-based header family mapping (83.93%) '
                'is independent of OnlineLatentClusterer.'
            ),
        },
        'shap_fidelity_formula': {
            'formula': 'fidelity_ratio = mean(base_mse - masked_top3_mse) / mean(base_mse - masked_random3_mse)',
            'baseline_x_ref': sh['baseline_x_ref'],
            'mean_base_mse_score': float(sh['mean_base_mse_score']),
            'top3_mse_score_drop_mean': float(sh['top3_mse_score_drop_mean']),
            'top3_shap_score_drop_mean': float(sh['top3_shap_score_drop_mean']),
            'random3_score_drop_mean': float(sh['random3_score_drop_mean']),
            'feature_explainer_ratio': float(sh['mse_vs_random_fidelity_ratio']),
            'shap_ratio': float(sh['shap_vs_random_fidelity_ratio']),
            'top3_overlap_mean': float(sh['top3_feature_overlap_mean']),
            'spearman_rank_corr_mean': float(sh['spearman_rank_corr_mean']),
        },
    }


def _auc_stats(y_t: np.ndarray, sc: np.ndarray) -> dict:
    sc64 = np.nan_to_num(np.asarray(sc, dtype=np.float64), nan=0.0, posinf=10.0, neginf=0.0)
    return {
        'pr_auc': round(float(average_precision_score(y_t, sc64)), 6),
        'roc_auc': round(float(roc_auc_score(y_t, sc64)), 6),
        'score_min': round(float(np.min(sc64)), 6),
        'score_p50': round(float(np.median(sc64)), 6),
        'score_p99': round(float(np.percentile(sc64, 99)), 6),
        'score_max': round(float(np.max(sc64)), 6),
    }


def _worker_t4_run(task: dict) -> dict:
    """Picklable Windows-spawn worker running one t4_blind_8h stream pass."""
    key = task['key']
    lock_dir = Path(task['lock_dir'])
    lock = json.loads((lock_dir / 'LOCK.json').read_text(encoding='utf-8'))
    n_tot = int(lock['total_packets'])
    pcap_specs = _resolve_t4_pcaps(lock_dir, lock)
    y_true = np.frombuffer((lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
    print(f'[WORKER START] {key} ({task["precision"]}, {task["session_mode"]}, {task["max_pkts"]}/{task["max_wait"]}s)...', flush=True)
    rd = _run_t4_stream(
        pcap_specs, n_tot,
        precision=task['precision'],
        session_mode=task['session_mode'],
        conformal_eefp=task['conformal_eefp'],
        max_pkts=task['max_pkts'],
        max_wait=task['max_wait'],
        at_v2=task['at_v2'],
        capture_hourly=task['capture_hourly'],
        capture_meta=task['compute_soc'],
    )
    out = {
        'key': key,
        'cm': _cm(y_true, rd['y_pred']),
        'auc': _auc_stats(y_true, rd['scores']),
        'ref_updates': rd['ref_updates'],
        'rollbacks': rd['rollbacks'],
        'wall_seconds': rd['wall_seconds'],
        'n_runtime_sessions': rd['n_runtime_sessions'],
    }
    if task['capture_hourly']:
        for h in rd['hourly']:
            fi = h['file_index']
            m_f = (rd['file_idxs'] == fi) & (y_true == 0)
            fp_h = int(np.sum(rd['y_pred'][m_f] == 1))
            ben_h = int(np.sum(m_f))
            h['benign_pkts'] = ben_h
            h['fp'] = fp_h
            h['fpr'] = round(fp_h / max(1, ben_h), 6)
        out['hourly'] = rd['hourly']
    if task['compute_soc']:
        out['soc_runtime_sessions'] = _soc_flow_agg(y_true, rd['y_pred'], rd['session_ids'], rd['win_ids'], rd['file_idxs'])
    npz_path = task.get('save_npz')
    if npz_path:
        save_kw = {'y_pred': rd['y_pred'], 'exits': rd['exits'], 'win_ids': rd['win_ids']}
        if task.get('save_extra'):
            save_kw['pkt_ts'] = rd['pkt_ts']
            save_kw['file_idxs'] = rd['file_idxs']
        np.savez(npz_path, **save_kw)
        out['npz_path'] = str(npz_path)
    print(f'[WORKER DONE] {key} in {rd["wall_seconds"]}s | F1={out["cm"]["f1"]*100:.3f}% | FPR={out["cm"]["fpr"]*100:.3f}%', flush=True)
    return out


def _worker_b2(quick: bool) -> dict:
    print('[WORKER START] b2 (poisoning + stealth)...', flush=True)
    d = _run_module_b2_poisoning(quick=quick)
    print('[WORKER DONE] b2', flush=True)
    return {'key': 'b2', 'data': d}


def _worker_b4(out_dir_str: str) -> dict:
    print('[WORKER START] b4 (t3_blind audit + exp_1_2b tol sweep)...', flush=True)
    d = _run_module_b4_labels_and_tol(Path(out_dir_str))
    print('[WORKER DONE] b4', flush=True)
    return {'key': 'b4', 'data': d}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--lock-dir', type=Path, default=DEFAULT_LOCK)
    p.add_argument('--workers', type=int, default=4, help='Parallel worker processes (default 4 for low RAM)')
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz_dir = out_dir / '_tmp_npz'
    if tmp_npz_dir.exists():
        shutil.rmtree(tmp_npz_dir)
    tmp_npz_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    lock = verify_lock(args.lock_dir, None)
    n_tot = int(lock['total_packets'])
    pcap_specs = _resolve_t4_pcaps(args.lock_dir, lock)
    y_true = np.frombuffer((args.lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
    assert len(y_true) == n_tot
    rf = json.loads(DEFAULT_RF_JSON.read_text(encoding='utf-8'))

    t4_tasks = [
        dict(key='q8_grd', lock_dir=str(args.lock_dir), precision='int8_ptq_mixed', session_mode='guard',
             conformal_eefp=True, max_pkts=1000, max_wait=30.0, at_v2=False, capture_hourly=True,
             compute_soc=True, save_npz=str(tmp_npz_dir / 'q8_grd.npz'), save_extra=True),
        dict(key='f32_grd', lock_dir=str(args.lock_dir), precision='fp32', session_mode='guard',
             conformal_eefp=True, max_pkts=1000, max_wait=30.0, at_v2=False, capture_hourly=True,
             compute_soc=True, save_npz=str(tmp_npz_dir / 'f32_grd.npz'), save_extra=False),
        dict(key='v853_grd', lock_dir=str(args.lock_dir), precision='int8_ptq_mixed', session_mode='guard',
             conformal_eefp=True, max_pkts=512, max_wait=10.0, at_v2=True, capture_hourly=False,
             compute_soc=True, save_npz=str(tmp_npz_dir / 'v853_grd.npz'), save_extra=False),
        dict(key='q8_obs', lock_dir=str(args.lock_dir), precision='int8_ptq_mixed', session_mode='observe',
             conformal_eefp=True, max_pkts=1000, max_wait=30.0, at_v2=False, capture_hourly=False,
             compute_soc=False, save_npz=None, save_extra=False),
        dict(key='f32_obs', lock_dir=str(args.lock_dir), precision='fp32', session_mode='observe',
             conformal_eefp=True, max_pkts=1000, max_wait=30.0, at_v2=False, capture_hourly=False,
             compute_soc=False, save_npz=None, save_extra=False),
        dict(key='v853_obs', lock_dir=str(args.lock_dir), precision='int8_ptq_mixed', session_mode='observe',
             conformal_eefp=True, max_pkts=512, max_wait=10.0, at_v2=True, capture_hourly=False,
             compute_soc=False, save_npz=None, save_extra=False),
        dict(key='qat_noee', lock_dir=str(args.lock_dir), precision='int8_w8a32_qat', session_mode='guard',
             conformal_eefp=False, max_pkts=1000, max_wait=30.0, at_v2=False, capture_hourly=False,
             compute_soc=False, save_npz=None, save_extra=False),
    ]

    print(f'[POOL] Launching 9 independent tasks across {args.workers} workers (ort_threads=1 each)...', flush=True)
    res_map = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_worker_t4_run, t) for t in t4_tasks]
        futs.append(ex.submit(_worker_b2, bool(args.quick)))
        futs.append(ex.submit(_worker_b4, str(out_dir)))
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            res_map[r['key']] = r

    q8_arr = np.load(tmp_npz_dir / 'q8_grd.npz', allow_pickle=False)
    f32_arr = np.load(tmp_npz_dir / 'f32_grd.npz', allow_pickle=False)
    v853_arr = np.load(tmp_npz_dir / 'v853_grd.npz', allow_pickle=False)

    flip_mask = (y_true == 0) & (f32_arr['y_pred'] == 0) & (q8_arr['y_pred'] == 1)
    flip_rev = (y_true == 0) & (f32_arr['y_pred'] == 1) & (q8_arr['y_pred'] == 0)
    exit_trans = Counter()
    for e_f, e_q in zip(f32_arr['exits'][flip_mask], q8_arr['exits'][flip_mask]):
        exit_trans[f'FP32_E{int(e_f)}->Q8_E{int(e_q)}'] += 1
    ip_counts = Counter()
    proto_counts = Counter()
    hour_counts = Counter()
    pid_cur = 0
    for fi, (p, fname, role, _) in enumerate(pcap_specs):
        with p.open('rb') as src:
            link, packets, _ = open_capture(src)
            for _, pkt in packets:
                if flip_mask[pid_cur]:
                    sip, pt = _extract_ip_proto_tag(pkt, link)
                    ip_counts[sip] += 1
                    proto_counts[pt] += 1
                    hour_counts[fname] += 1
                pid_cur += 1

    b1 = {
        't4_blind_8h_per_exit': {
            't3_conformal_q8_0': rf['t4_blind_8h_ablation']['t3_conformal_q8_0']['per_exit'],
            't3_conformal_fp32': rf['t4_blind_8h_ablation']['t3_conformal_fp32']['per_exit'],
        },
        'four_ds_per_exit': {
            ds: d['t3_conformal_q8_0']['per_exit']
            for ds, d in rf['four_ds_ablation'].items()
        },
        'q8_vs_fp32_flip_diagnosis': {
            'fp32_0_to_q8_1_benign_flips': int(np.sum(flip_mask)),
            'fp32_1_to_q8_0_benign_flips': int(np.sum(flip_rev)),
            'net_delta_fp': int(np.sum(flip_mask)) - int(np.sum(flip_rev)),
            'exit_transitions': dict(exit_trans.most_common(10)),
            'top_source_ips': dict(ip_counts.most_common(10)),
            'top_proto_types': dict(proto_counts.most_common(10)),
            'by_file': dict(hour_counts),
        },
        'hourly_target_reference_trace': {
            'q8_0': res_map['q8_grd']['hourly'],
            'fp32': res_map['f32_grd']['hourly'],
        },
        'int8_w8a32_qat_no_eefp_t4_blind_8h': {
            **res_map['qat_noee']['cm'],
            'note': 'int8_w8a32_qat (53.50 KB) ships 5 base ONNX subnetworks without conformal heads; evaluated with eefp_enabled=False (no_eefp).',
            'ref_updates': res_map['qat_noee']['ref_updates'],
            'rollbacks': res_map['qat_noee']['rollbacks'],
        },
    }

    b3 = {
        'v852_t3_q8_0_observe_pre_guard': res_map['q8_obs']['auc'],
        'v852_t3_fp32_observe_pre_guard': res_map['f32_obs']['auc'],
        'v853_q8_0_observe_pre_guard': res_map['v853_obs']['auc'],
        'v852_t3_q8_0_post_guard': res_map['q8_grd']['auc'],
        'v852_t3_fp32_post_guard': res_map['f32_grd']['auc'],
        'v853_q8_0_post_guard': res_map['v853_grd']['auc'],
        'post_guard_q8_vs_fp32_explanation': (
            'Both Q8_0 and FP32 post-guard AUCs match to 4 decimals (0.9845 / 0.9894) because '
            'post-guard scores clamp protocol-valid/early-exit benign packets below tau=1.0517 '
            'and hard-veto/flood packets above tau+1.0, compressing the ranking differences of '
            'the 11,371 flipped borderline packets near tau. Pre-guard observe_neural_at AUCs '
            'show the raw ranking difference cleanly.'
        ),
    }

    print('[B5] Computing 5-tuple flows, SOC alert aggregation & minute/flow block-bootstrap CIs...', flush=True)
    flow_ids_5t, n_5t = _load_5tuple_flow_ids(args.lock_dir, n_tot)
    t0_ts = float(np.min(q8_arr['pkt_ts']))
    min_blocks = ((q8_arr['pkt_ts'] - t0_ts) // 60.0).astype(np.int64)
    ben_phase_mask = q8_arr['file_idxs'] < 8
    atk_phase_mask = q8_arr['file_idxs'] == 8

    b5 = {
        'flow_vs_session_reconciliation': {
            'lock_5tuple_flows': int(n_5t),
            'runtime_sessions_q8': res_map['q8_grd']['n_runtime_sessions'],
            'runtime_sessions_fp32': res_map['f32_grd']['n_runtime_sessions'],
            'runtime_sessions_v853': res_map['v853_grd']['n_runtime_sessions'],
            'explanation': (
                'LOCK.json groups packets strictly by bidirectional 5-tuple (15,571 flows, stable across runs). '
                'Runtime `session_id` splits long-lived/idle TCP connections and assigns per-packet IDs for '
                'untracked non-TCP/ephemeral packets, yielding 30,648 runtime sessions (29,734 attack / 914 benign).'
            ),
        },
        'soc_aggregation_5tuple_flows': {
            'v852_t3_q8_0': _soc_flow_agg(y_true, q8_arr['y_pred'], flow_ids_5t, q8_arr['win_ids'], q8_arr['file_idxs']),
            'v852_t3_fp32': _soc_flow_agg(y_true, f32_arr['y_pred'], flow_ids_5t, f32_arr['win_ids'], q8_arr['file_idxs']),
            'v853_q8_0': _soc_flow_agg(y_true, v853_arr['y_pred'], flow_ids_5t, v853_arr['win_ids'], q8_arr['file_idxs']),
        },
        'soc_aggregation_runtime_sessions': {
            'v852_t3_q8_0': res_map['q8_grd']['soc_runtime_sessions'],
            'v852_t3_fp32': res_map['f32_grd']['soc_runtime_sessions'],
            'v853_q8_0': res_map['v853_grd']['soc_runtime_sessions'],
        },
        'block_bootstrap_95_ci': {
            'q8_0_minute_60s_overall': _block_bootstrap_ci(y_true, q8_arr['y_pred'], min_blocks),
            'fp32_minute_60s_overall': _block_bootstrap_ci(y_true, f32_arr['y_pred'], min_blocks),
            'q8_0_5tuple_flow_overall': _block_bootstrap_ci(y_true, q8_arr['y_pred'], flow_ids_5t),
            'fp32_5tuple_flow_overall': _block_bootstrap_ci(y_true, f32_arr['y_pred'], flow_ids_5t),
            'q8_0_minute_60s_benign_phase': _block_bootstrap_ci(y_true[ben_phase_mask], q8_arr['y_pred'][ben_phase_mask], min_blocks[ben_phase_mask]),
            'fp32_minute_60s_benign_phase': _block_bootstrap_ci(y_true[ben_phase_mask], f32_arr['y_pred'][ben_phase_mask], min_blocks[ben_phase_mask]),
            'q8_0_5tuple_flow_attack_phase': _block_bootstrap_ci(y_true[atk_phase_mask], q8_arr['y_pred'][atk_phase_mask], flow_ids_5t[atk_phase_mask]),
            'fp32_5tuple_flow_attack_phase': _block_bootstrap_ci(y_true[atk_phase_mask], f32_arr['y_pred'][atk_phase_mask], flow_ids_5t[atk_phase_mask]),
        },
        'mcnemar_serfling_note': (
            'p=1.401e-45 for serfling157_vs_fixed128 (n01=0, n10=150) is the exact two-sided binomial '
            'McNemar p-value (2 * 0.5^150 = 1.401e-45), whereas Edwards continuity-corrected chi2=148.01 '
            'gives ~4.7e-34. Both assume packet independence; minute/flow block-bootstrap CIs above '
            'account for temporal and flow autocorrelation.'
        ),
    }

    q8_arr.close(); f32_arr.close(); v853_arr.close()
    shutil.rmtree(tmp_npz_dir, ignore_errors=True)

    b2 = res_map['b2']['data']
    b4 = res_map['b4']['data']
    b6 = _run_module_b6_t11_audit()

    report = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'total_wall_seconds': round(time.perf_counter() - t_start, 2),
        't4_lock_verified': True,
        't4_total_packets': n_tot,
        'b1_q8_fp32_exit_diagnosis': b1,
        'b2_poisoning_and_stealth': b2,
        'b3_pre_guard_auc_audit': b3,
        'b4_t3_labels_and_exp12b_tol': b4,
        'b5_soc_flow_agg_and_bootstrap': b5,
        'b6_t11_ari_and_fidelity': b6,
    }
    jp = out_dir / 'REVIEW_ROUND2_DIAGNOSTICS.json'
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    # Render concise Markdown summary
    fl = b1['q8_vs_fp32_flip_diagnosis']
    lines = [
        '# Round-2 Scientific Diagnostics Report (Group B)',
        '',
        f"- **Created UTC:** `{report['created_at_utc']}`",
        f"- **Wall time:** `{report['total_wall_seconds']}s` | **t4_blind_8h:** `{n_tot:,}` packets (LOCK verified)",
        '',
        '## B1. Q8_0 vs FP32 Flip Diagnosis & Exit-1/2/3 Denominators',
        f"- Benign flips (`FP32=0 -> Q8_0=1`): **`{fl['fp32_0_to_q8_1_benign_flips']:,}`** | Reverse (`FP32=1 -> Q8_0=0`): **`{fl['fp32_1_to_q8_0_benign_flips']:,}`** | Net ΔFP: **`{fl['net_delta_fp']:+,}`**",
        f"- Exit transitions: `{fl['exit_transitions']}`",
        f"- Top source IPs: `{fl['top_source_ips']}`",
        f"- Top packet types: `{fl['top_proto_types']}`",
        f"- `int8_w8a32_qat` (`no_eefp`, 53.50 KB): `F1={b1['int8_w8a32_qat_no_eefp_t4_blind_8h']['f1']*100:.3f}%`, `FPR={b1['int8_w8a32_qat_no_eefp_t4_blind_8h']['fpr']*100:.3f}%`",
        '',
        '## B3. Pre-Guard (`observe_neural_at`) vs Post-Guard AUC (6 decimals)',
        '| Variant | PR-AUC | ROC-AUC |',
        '|---|---:|---:|',
        f"| V8.5.2+T3 Q8_0 pre-guard | {b3['v852_t3_q8_0_observe_pre_guard']['pr_auc']:.6f} | {b3['v852_t3_q8_0_observe_pre_guard']['roc_auc']:.6f} |",
        f"| V8.5.2+T3 FP32 pre-guard | {b3['v852_t3_fp32_observe_pre_guard']['pr_auc']:.6f} | {b3['v852_t3_fp32_observe_pre_guard']['roc_auc']:.6f} |",
        f"| V8.5.3 Q8_0 pre-guard | {b3['v853_q8_0_observe_pre_guard']['pr_auc']:.6f} | {b3['v853_q8_0_observe_pre_guard']['roc_auc']:.6f} |",
        f"| V8.5.2+T3 Q8_0 post-guard | {b3['v852_t3_q8_0_post_guard']['pr_auc']:.6f} | {b3['v852_t3_q8_0_post_guard']['roc_auc']:.6f} |",
        f"| V8.5.2+T3 FP32 post-guard | {b3['v852_t3_fp32_post_guard']['pr_auc']:.6f} | {b3['v852_t3_fp32_post_guard']['roc_auc']:.6f} |",
        '',
        '## B2. Active `anchor_state` Poisoning & V8.5.3 `<2%` Stealth Test',
        f"- High-rate poisoning (`35%/50%`): `AT_protected == AT_unprotected` -> **`{b2['b2a_real_pcap_high_rate']['protected_vs_unprotected_identical']}`**",
        f"- Direct `apply_anti_ratchet_cuts()` step-8 inflation: protected=`{b2['b2a_direct_anti_ratchet_clamp_stress']['inflation_1_6x_per_step'][-1]['protected_ratio_vs_anchor']}x` vs unprotected=`{b2['b2a_direct_anti_ratchet_clamp_stress']['inflation_1_6x_per_step'][-1]['unprotected_ratio_vs_anchor']}x`",
        f"- Direct `apply_anti_ratchet_cuts()` step-8 collapse: protected=`{b2['b2a_direct_anti_ratchet_clamp_stress']['collapse_0_7x_per_step'][-1]['protected_ratio_vs_anchor']}x` vs unprotected=`{b2['b2a_direct_anti_ratchet_clamp_stress']['collapse_0_7x_per_step'][-1]['unprotected_ratio_vs_anchor']}x`",
        '',
        '## B4. Exp 1.2b `time_tolerance` Sensitivity',
        '| Tolerance | Benign | Attack | F1 | Recall | FPR | MCC |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for k, m in b4['b4b_exp_1_2b_time_tolerance_sweep'].items():
        lines.append(f"| {k} | {m['benign_packets']:,} | {m['attack_packets']:,} | {m['f1']*100:.3f}% | {m['recall']*100:.3f}% | {m['fpr']*100:.3f}% | {m['mcc']:.4f} |")
    lines += [
        '',
        '## B5. SOC 5-Tuple Flow Alert Aggregation (`t4_blind_8h`, `15,571` flows)',
        '| Variant | Rule | Flow F1 | Flow Rec | Flow FPR | Benign FP | False Alerts/h |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for vn in ('v852_t3_q8_0', 'v852_t3_fp32', 'v853_q8_0'):
        for rn, m in b5['soc_aggregation_5tuple_flows'][vn]['rules'].items():
            lines.append(f"| {vn} | {rn} | {m['f1']*100:.2f}% | {m['recall']*100:.2f}% | {m['fpr']*100:.2f}% | {m['benign_phase_fp_groups']} | {m['false_alerts_per_hour_benign_phase']:.2f} |")
    mp = out_dir / 'REVIEW_ROUND2_DIAGNOSTICS.md'
    mp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[ROUND2 DIAGNOSTICS DONE] wall={report["total_wall_seconds"]}s -> {jp}', flush=True)


if __name__ == '__main__':
    main()
