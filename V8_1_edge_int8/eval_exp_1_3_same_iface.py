# -*- coding: utf-8 -*-
"""Exp 1.3 — Same-Interface (`wlan0`, `EN10MB`) Lock, 5-Tuple Label & Blind Evaluator.

Addresses the #1 physical-testbed gap in the ARS-Codex Re-Review:
  - Previous `Exp 1.2b` ran benign sensors on loopback (`127.0.0.11..26`) and attacks from
    LAN (`192.168.1.233`), captured with `tcpdump -i any` (`LINUX_SLL2 = 276`).
  - `Exp 1.3` captures BOTH benign MQTT clients and 8 shuffled attack bursts from the SAME
    LAN IP on a single physical Ethernet/Wi-Fi interface (`wlan0`, `EN10MB = 1`, ZERO loopback
    packets). Benign vs attack flows sharing the exact same source IP are separated with 100%
    ground-truth precision using `benign_5tuples.json` (logged OS-assigned client 5-tuples).

Stages:
  Stage A (`lock`): Verifies `datalink == 1 (EN10MB)` and `0` loopback (`127.x.x.x` / `::1`)
    packets, assigns exact 5-tuple ground-truth labels, exports `flow_labels.csv`,
    `packet_labels.u8`, `packet_type_ids.u8`, `sample_50_flows_audit.csv`, and SHA-256 `LOCK.json`.
  Stage B (`eval`): Runs `verify_lock()`, evaluates locked runtime configs via `runtime/run.py
    --ort-threads 1`, computes exact integer CM metrics, Macro-Recall(8), per-exit breakdown,
    quiet-gap vs attack-burst benign FPR, 5-tuple flow + SOC aggregation, `time_tolerance`
    sweep `{0.9, 1.0, 1.5, 2.0}s`, and same-interface feature-distribution parity audit.
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import csv
import datetime
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_t2_locked import verify_lock
from label_and_lock import (
    extract_tuple,
    flow_key_str,
    load_attack_events,
    match_attack_event_record,
    open_pcap_any,
    sha256_file,
)
from soc_flow_correlator import CausalSocFlowCorrelator, evaluate_all_soc_rules
from t4_feature_extract import extract_pcaps_to_features

CONFIGS = {
    't3_conformal_q8_0': [
        '--precision', 'int8_ptq_mixed',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
    ],
    't3_conformal_fp32': [
        '--precision', 'fp32',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp',
    ],
    'no_at_q8_0': [
        '--precision', 'int8_ptq_mixed',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--fixed',
    ],
    'v853_at_v2_q8_0': [
        '--precision', 'int8_ptq_mixed',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--at-v2',
        '--max-packets', '512', '--max-buffer-seconds', '10.0',
    ],
    'v853_at_v2_fp32': [
        '--precision', 'fp32',
        '--adaptive-behavior', '--continuous-stream', '--conformal-eefp', '--at-v2',
        '--max-packets', '512', '--max-buffer-seconds', '10.0',
    ],
}

FEATURE_COLS = (
    (0, 'canonical.frame.len'),
    (1, 'canonical.ip.len'),
    (13, 'tcp.window'),
    (69, 'flow.unique_windows'),
)

TOL_SWEEP_VALUES = (0.9, 1.0, 1.5, 2.0)


def _is_loopback(ip: str) -> bool:
    return ip.startswith('127.') or ip == '::1'


def _exit_bucket(scorer: str) -> int:
    s = scorer or ''
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 0
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 1
    return 2


def _cm_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    tnr = tn / (tn + fp) if (tn + fp) else None
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    bal_acc = 0.5 * ((rec or 0.0) + (tnr or 0.0)) if (rec is not None and tnr is not None) else None
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    return {
        'total_packets': int(n),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'attack_rate': float((tp + fn) / n) if n else 0.0,
        'precision': float(prec) if prec is not None else None,
        'recall': float(rec) if rec is not None else None,
        'f1': float(f1) if f1 is not None else None,
        'fpr': float(fpr) if fpr is not None else None,
        'mcc': float(mcc),
        'balanced_accuracy': float(bal_acc) if bal_acc is not None else None,
    }


def _load_benign_5tuples(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding='utf-8'))
    by_fkey = defaultdict(list)
    for row in doc.get('tuples', []):
        fkey = row['flow_key']
        t0 = float(row['connect_epoch'])
        t1 = float(row['disconnect_epoch']) if row.get('disconnect_epoch') is not None else float('inf')
        by_fkey[fkey].append((t0, t1, row.get('client_id', '')))
    return by_fkey


def _is_logged_benign_packet(fkey: str, ts_f: float, benign_map: dict, tol: float) -> bool:
    windows = benign_map.get(fkey)
    if not windows:
        return False
    for t0, t1, _ in windows:
        if (t0 - tol) <= ts_f <= (t1 + tol):
            return True
    return False


def _label_packets_for_tol(pcap_paths: list, benign_map: dict, events: list, tol: float) -> tuple:
    """Two-pass exact 5-tuple labeler with strict same-interface benign precedence."""
    attack_flow_votes = {}
    attack_flow_starts = {}

    for pcap_path in pcap_paths:
        f, link, reader = open_pcap_any(pcap_path)
        try:
            for ts, buf in reader:
                ts_f = float(ts)
                tup = extract_tuple(buf, link) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                _, sip, _, dip, _ = tup
                fkey = flow_key_str(tup)
                if _is_logged_benign_packet(fkey, ts_f, benign_map, tol):
                    continue
                ev = match_attack_event_record(sip, dip, ts_f, events, tol)
                if ev is not None:
                    votes = attack_flow_votes.setdefault(fkey, Counter())
                    votes[ev['attack_type']] += 1
                    attack_flow_starts.setdefault(fkey, set()).add((float(ev['start_epoch']), ev['attack_type']))
        finally:
            f.close()

    attack_flow_type = {k: v.most_common(1)[0][0] for k, v in attack_flow_votes.items()}
    attack_flow_event_starts = {k: sorted(v, key=lambda pair: pair[0]) for k, v in attack_flow_starts.items()}
    type_table = sorted(set(attack_flow_type.values()))
    type_to_id = {name: i + 1 for i, name in enumerate(type_table)}

    labels = []
    tids = []
    sources = []  # 'benign_logged', 'benign_background', 'attack'
    for pcap_path in pcap_paths:
        f, link, reader = open_pcap_any(pcap_path)
        try:
            for ts, buf in reader:
                ts_f = float(ts)
                tup = extract_tuple(buf, link) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                _, sip, _, dip, _ = tup
                fkey = flow_key_str(tup)
                if _is_logged_benign_packet(fkey, ts_f, benign_map, tol):
                    labels.append(0)
                    tids.append(0)
                    sources.append('benign_logged')
                    continue
                ev = match_attack_event_record(sip, dip, ts_f, events, tol)
                matched = None
                if ev is not None:
                    matched = ev['attack_type']
                elif fkey in attack_flow_type:
                    ev_list = attack_flow_event_starts.get(fkey, ())
                    prior = [atype for ev_start, atype in ev_list if ev_start <= ts_f + tol]
                    matched = prior[-1] if prior else attack_flow_type[fkey]
                if matched is not None:
                    labels.append(1)
                    tids.append(type_to_id[matched])
                    sources.append('attack')
                else:
                    labels.append(0)
                    tids.append(0)
                    sources.append('benign_background')
        finally:
            f.close()

    return (
        np.asarray(labels, dtype=np.uint8),
        np.asarray(tids, dtype=np.uint8),
        type_table,
        sources,
    )


def lock_same_iface_dataset(
    pcap_paths: list,
    benign_5tuples_path: Path,
    attack_log_path: Path,
    lock_out: Path,
    time_tolerance: float = 1.5,
    seed: int = 20261224,
    allow_non_en10mb: bool = False,
) -> dict:
    """Stage A: Enforce EN10MB + 0 loopback, label via 5-tuple precedence, write LOCK.json."""
    for p in pcap_paths:
        if not p.is_file():
            raise FileNotFoundError(f'Missing PCAP: {p}')
    if not benign_5tuples_path.is_file():
        raise FileNotFoundError(f'Missing benign_5tuples.json: {benign_5tuples_path}')
    if not attack_log_path.is_file():
        raise FileNotFoundError(f'Missing attack_log.csv: {attack_log_path}')

    benign_map = _load_benign_5tuples(benign_5tuples_path)
    events = load_attack_events(attack_log_path)
    if not benign_map:
        raise RuntimeError('benign_5tuples.json contains 0 benign 5-tuples!')
    if not events:
        raise RuntimeError('attack_log.csv contains 0 attack events!')

    # Hard interface & zero-loopback audit before labeling
    datalinks = {}
    loopback_pkts = 0
    total_audit_pkts = 0
    for p in pcap_paths:
        f, link, reader = open_pcap_any(p)
        datalinks[p.name] = int(link)
        if (not allow_non_en10mb) and int(link) != 1:
            f.close()
            raise RuntimeError(
                f'Exp 1.3 requires LINKTYPE_ETHERNET (EN10MB=1), got datalink={link} in {p.name}. '
                'Capture with `tcpdump -i wlan0` (NOT `-i any`).'
            )
        try:
            for _ts, buf in reader:
                total_audit_pkts += 1
                tup = extract_tuple(buf, link)
                if tup is not None:
                    _, sip, _, dip, _ = tup
                    if _is_loopback(sip) or _is_loopback(dip):
                        loopback_pkts += 1
        finally:
            f.close()

    if loopback_pkts > 0:
        raise RuntimeError(
            f'Exp 1.3 REJECTED: found {loopback_pkts:,} loopback (127.x.x.x / ::1) packets! '
            'All benign and attack traffic must traverse the same physical LAN interface.'
        )

    lock_out.mkdir(parents=True, exist_ok=True)
    y_true, pkt_tids, type_table, pkt_sources = _label_packets_for_tol(
        pcap_paths, benign_map, events, time_tolerance
    )

    flows = OrderedDict()
    active_seg = {}  # flow_key -> (seg_id, last_lbl, last_ts)
    reused_5tuple_segments = 0
    benign_client_ips = set()
    attack_src_ips = set()
    attack_pkt_counts = Counter()
    source_counts = Counter(pkt_sources)
    input_meta = []
    idx = 0

    for p in pcap_paths:
        f, link, reader = open_pcap_any(p)
        n_pkt = n_atk = 0
        try:
            for ts, buf in reader:
                ts_f = float(ts)
                tup = extract_tuple(buf, link) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                proto, sip, sp, dip, dp = tup
                fkey = flow_key_str(tup)
                lbl = int(y_true[idx])
                tid = int(pkt_tids[idx])
                src_kind = pkt_sources[idx]
                idx += 1
                n_pkt += 1
                if lbl == 1:
                    n_atk += 1
                    atype = type_table[tid - 1]
                    attack_pkt_counts[atype] += 1
                    if dip == events[0].get('target_ip'):
                        attack_src_ips.add(sip)
                    elif sip == events[0].get('target_ip'):
                        attack_src_ips.add(dip)
                    else:
                        attack_src_ips.add(sip)
                else:
                    atype = 'benign'
                    if src_kind == 'benign_logged':
                        # Record client LAN IP (non-broker endpoint when broker matches)
                        tgt = events[0].get('target_ip', '')
                        if tgt and dip == tgt:
                            benign_client_ips.add(sip)
                        elif tgt and sip == tgt:
                            benign_client_ips.add(dip)
                        else:
                            benign_client_ips.add(sip)

                # Split ephemeral-port-reused 5-tuples into distinct TCP connection lifecycles
                prev_seg = active_seg.get(fkey)
                if prev_seg is None:
                    seg_id = 0
                elif prev_seg[1] != lbl:
                    seg_id = prev_seg[0] + 1
                    reused_5tuple_segments += 1
                else:
                    seg_id = prev_seg[0]
                active_seg[fkey] = (seg_id, lbl, ts_f)
                seg_key = fkey if seg_id == 0 else f'{fkey}#reuse{seg_id}'

                rec = flows.get(seg_key)
                if rec is None:
                    rec = {
                        'flow_key': seg_key,
                        'capture_role': 'same_iface_interleaved',
                        'proto': proto,
                        'src_ip': sip,
                        'sport': sp,
                        'dst_ip': dip,
                        'dport': dp,
                        'first_ts': ts_f,
                        'last_ts': ts_f,
                        'packets': 0,
                        'bytes': 0,
                        'label': lbl,
                        '_atk_votes': Counter(),
                        '_src_kind': Counter(),
                    }
                    flows[seg_key] = rec
                rec['first_ts'] = min(rec['first_ts'], ts_f)
                rec['last_ts'] = max(rec['last_ts'], ts_f)
                rec['packets'] += 1
                rec['bytes'] += len(buf)
                rec['_src_kind'][src_kind] += 1
                if lbl == 1:
                    rec['label'] = 1
                    rec['_atk_votes'][atype] += 1
        finally:
            f.close()
        input_meta.append({
            'file': str(p),
            'name': p.name,
            'role': 'same_iface_interleaved',
            'datalink': datalinks[p.name],
            'packets': n_pkt,
            'attack_packets': n_atk,
            'benign_packets': n_pkt - n_atk,
            'bytes': p.stat().st_size,
            'sha256': sha256_file(p),
        })

    overlap_ips = sorted(benign_client_ips & attack_src_ips)
    same_ip_overlap_verified = bool(overlap_ips)

    flow_rows = []
    flow_atk_counts = Counter()
    for rec in flows.values():
        votes = rec.pop('_atk_votes')
        rec.pop('_src_kind')
        atk_type = votes.most_common(1)[0][0] if votes else 'benign'
        rec['attack_type'] = atk_type
        flow_atk_counts[atk_type] += 1
        flow_rows.append(rec)

    if sum(r['packets'] for r in flow_rows if r['label'] == 1) != int(np.sum(y_true == 1)):
        raise RuntimeError('Flow-level vs packet-level attack count mismatch in Exp 1.3!')

    fieldnames = [
        'flow_key', 'capture_role', 'proto', 'src_ip', 'sport', 'dst_ip', 'dport',
        'first_ts', 'last_ts', 'packets', 'bytes', 'label', 'attack_type',
    ]
    flow_csv = lock_out / 'flow_labels.csv'
    with flow_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flow_rows)

    pkt_u8 = lock_out / 'packet_labels.u8'
    pkt_u8.write_bytes(y_true.tobytes())
    pkt_tid_u8 = lock_out / 'packet_type_ids.u8'
    pkt_tid_u8.write_bytes(pkt_tids.tobytes())

    # Stratified sample of up to 50 flows for manual audit
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for row in flow_rows:
        by_type[row['attack_type']].append(row)
    sample = []
    types_sorted = sorted(by_type)
    per_bucket = max(1, 50 // max(1, len(types_sorted)))
    for tname in types_sorted:
        pool = list(by_type[tname])
        rng.shuffle(pool)
        sample.extend(pool[:per_bucket])
    if len(sample) < min(50, len(flow_rows)):
        picked = {r['flow_key'] for r in sample}
        rem = [r for r in flow_rows if r['flow_key'] not in picked]
        rng.shuffle(rem)
        sample.extend(rem[:max(0, 50 - len(sample))])
    sample = sample[:50]
    audit_csv = lock_out / 'sample_50_flows_audit.csv'
    with audit_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sample)

    shutil.copy2(attack_log_path, lock_out / 'attack_log.csv')
    shutil.copy2(benign_5tuples_path, lock_out / 'benign_5tuples.json')
    lock_doc = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'experiment': 'exp_1_3_same_interface_lan',
        'locked_before_first_model_run': True,
        'policy': 'Pre-evaluation SHA-256 lock for Exp 1.3 same-interface wlan0 EN10MB interleaved capture.',
        'datalinks': datalinks,
        'loopback_packets': int(loopback_pkts),
        'same_ip_overlap_verified': same_ip_overlap_verified,
        'overlapping_lan_ips': overlap_ips,
        'time_tolerance_seconds': float(time_tolerance),
        'total_packets': int(len(y_true)),
        'total_flows': int(len(flow_rows)),
        'reused_5tuple_segments': int(reused_5tuple_segments),
        'benign_mqtt_logged_packets': int(source_counts['benign_logged']),
        'benign_background_packets': int(source_counts['benign_background']),
        'attack_packets': int(source_counts['attack']),
        'attack_packets_by_type': dict(sorted(attack_pkt_counts.items())),
        'attack_type_table': type_table,
        'flows_by_type': dict(sorted(flow_atk_counts.items())),
        'inputs_pcaps': input_meta,
        'artifacts': {
            'attack_log.csv': sha256_file(attack_log_path),
            'benign_5tuples.json': sha256_file(benign_5tuples_path),
            'flow_labels.csv': sha256_file(flow_csv),
            'packet_labels.u8': sha256_file(pkt_u8),
            'packet_type_ids.u8': sha256_file(pkt_tid_u8),
            'sample_50_flows_audit.csv': sha256_file(audit_csv),
        },
    }
    lock_path = lock_out / 'LOCK.json'
    lock_path.write_text(json.dumps(lock_doc, indent=2), encoding='utf-8')
    print(
        f'[EXP 1.3 LOCK OK] pkts={len(y_true):,} | flows={len(flow_rows):,} | '
        f'loopback=0 | en10mb_links={datalinks} | same_ip_overlap={same_ip_overlap_verified} ({overlap_ips}) | '
        f'ben_logged={source_counts["benign_logged"]:,} ben_bg={source_counts["benign_background"]:,} atk={source_counts["attack"]:,}',
        flush=True,
    )
    return lock_doc


def _run_edge(pcap_paths: list, flags: list, tmp_dir: Path, no_freeze_path: Path) -> tuple:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    cmd = [
        sys.executable, str(EDGE_ROOT / 'runtime' / 'run.py'),
        '--pcap', *[str(p) for p in pcap_paths],
        '--ort-threads', '1',
        '--freeze-marker', str(no_freeze_path),
        '--out', str(tmp_dir),
        *flags,
    ]
    t0 = time.perf_counter()
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    summary = json.loads((tmp_dir / 'summary.json').read_text(encoding='utf-8'))
    return summary, wall


def _feature_parity_stats(pcap_paths: list, y_true: np.ndarray) -> dict:
    X, extract_s = extract_pcaps_to_features(pcap_paths, window_size=1000)
    ben_m = y_true == 0
    atk_m = y_true == 1
    feats = {}
    for col_idx, col_name in FEATURE_COLS:
        col = X[:, col_idx].astype(np.float64)
        feats[col_name] = {
            'benign_p10_p50_p90': [float(v) for v in np.quantile(col[ben_m], [0.1, 0.5, 0.9])] if np.any(ben_m) else None,
            'attack_p10_p50_p90': [float(v) for v in np.quantile(col[atk_m], [0.1, 0.5, 0.9])] if np.any(atk_m) else None,
        }
    return {
        'n_packets': int(X.shape[0]),
        'n_features': int(X.shape[1]),
        'extract_seconds': round(extract_s, 4),
        'features': feats,
    }


def eval_same_iface_dataset(
    lock_dir: Path,
    benign_5tuples_path: Path,
    attack_log_path: Path,
    out_dir: Path,
    selected_configs: list,
    time_tol: float = 1.5,
) -> dict:
    """Stage B: Blind evaluation of verified LOCK.json + tolerance sweep + feature parity."""
    lock_doc = verify_lock(lock_dir, attack_log_path)
    pcap_paths = [Path(e['file']) for e in lock_doc['inputs_pcaps']]
    expected_n = int(lock_doc['total_packets'])
    attack_table = list(lock_doc['attack_type_table'])
    y_true = np.frombuffer((lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
    pkt_tids = np.frombuffer((lock_dir / 'packet_type_ids.u8').read_bytes(), dtype=np.uint8)
    if len(y_true) != expected_n or len(pkt_tids) != expected_n:
        raise RuntimeError('Label array length mismatch vs LOCK.json total_packets')

    benign_map = _load_benign_5tuples(benign_5tuples_path)
    events = load_attack_events(attack_log_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    no_freeze = out_dir / '_no_freeze_marker.json'

    def _in_burst(ts: float) -> bool:
        for ev in events:
            if (ev['start_epoch'] - time_tol) <= ts <= (ev['end_epoch'] + time_tol):
                return True
        return False

    feat_parity = _feature_parity_stats(pcap_paths, y_true)
    # Precompute 5-tuple keys & protocols per packet in exact stream order for SOC correlator v2
    pkt_fkeys = []
    pkt_protos = []
    for p in pcap_paths:
        _fp, _lk, _rd = open_pcap_any(p)
        try:
            for _ts, _buf in _rd:
                _tup = extract_tuple(_buf, _lk) or ('RAW', '0.0.0.0', 0, '0.0.0.0', 0)
                pkt_fkeys.append(flow_key_str(_tup))
                pkt_protos.append(_tup[0])
        finally:
            _fp.close()
    if len(pkt_fkeys) != expected_n:
        raise RuntimeError(f'PCAP tuple count mismatch: {len(pkt_fkeys)} != {expected_n}')

    # Precompute tolerance sweep labels once (no extra ONNX runs!)
    tol_labels = {}
    for tv in TOL_SWEEP_VALUES:
        yl, _, _, _ = _label_packets_for_tol(pcap_paths, benign_map, events, tv)
        tol_labels[f'tol_{tv:.1f}s'] = yl

    results = {}
    for cfg_name in selected_configs:
        flags = CONFIGS[cfg_name]
        tmp_dir = out_dir / f'_tmp_exp13_{cfg_name}'
        print(f'[EXP 1.3 EVAL] Running {cfg_name} ({expected_n:,} pkts)...', flush=True)
        summary, wall = _run_edge(pcap_paths, flags, tmp_dir, no_freeze)
        pred_csv = tmp_dir / 'predictions.csv'

        y_pred = np.empty(expected_n, dtype=np.uint8)
        scores = np.empty(expected_n, dtype=np.float32)
        exits = np.empty(expected_n, dtype=np.uint8)
        wins = np.empty(expected_n, dtype=np.int32)
        flow_counts = defaultdict(lambda: [0, 0, 0, 0])  # total, true_atk, pred_alert, post_w5_alert
        soc_corr = CausalSocFlowCorrelator()
        eval_active_seg = {}
        quiet_fp = quiet_tn = burst_fp = burst_tn = 0

        idx = 0
        with pred_csv.open('r', encoding='utf-8', newline='') as f:
            rdr = csv.reader(f)
            hdr = next(rdr)
            i_p = hdr.index('operational_attack')
            i_s = hdr.index('score')
            i_sc = hdr.index('scorer')
            i_ps = hdr.index('protocol_status')
            i_t = hdr.index('epoch_time')
            i_sid = hdr.index('session_id')
            i_w = hdr.index('window')
            for row in rdr:
                yp = 1 if int(row[i_p]) == 1 else 0
                yt = int(y_true[idx])
                ts = float(row[i_t])
                w = int(row[i_w])
                sid = row[i_sid]
                sc_kind = row[i_sc]
                p_status = row[i_ps]
                fk = pkt_fkeys[idx]
                pr = pkt_protos[idx]
                y_pred[idx] = yp
                scores[idx] = float(row[i_s])
                exits[idx] = _exit_bucket(sc_kind)
                wins[idx] = w

                # Label-free ephemeral-port-reuse split (idle gap > 30.0s starts a new flow segment)
                prev_es = eval_active_seg.get(fk)
                if prev_es is None:
                    eseg = 0
                elif (ts - prev_es[1]) > 30.0:
                    eseg = prev_es[0] + 1
                else:
                    eseg = prev_es[0]
                eval_active_seg[fk] = (eseg, ts)
                fk_seg = fk if eseg == 0 else f'{fk}#seg{eseg}'
                soc_corr.observe(fk_seg, pr, ts, w, yp, sc_kind, p_status)
                st_f = soc_corr.flows[fk_seg]
                if yt == 1:
                    st_f.y_true = 1
                    tid = int(pkt_tids[idx])
                    if 0 < tid <= len(attack_table):
                        st_f.attack_type = attack_table[tid - 1]

                fc = flow_counts[sid]
                fc[0] += 1
                if yt == 1:
                    fc[1] += 1
                if yp == 1:
                    fc[2] += 1
                    if w > 5:
                        fc[3] += 1
                if yt == 0:
                    if _in_burst(ts):
                        if yp == 1:
                            burst_fp += 1
                        else:
                            burst_tn += 1
                    else:
                        if yp == 1:
                            quiet_fp += 1
                        else:
                            quiet_tn += 1
                idx += 1
        if idx != expected_n:
            raise RuntimeError(f'Row mismatch for {cfg_name}: {idx} != {expected_n}')
        shutil.rmtree(tmp_dir)

        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        m = _cm_metrics(tp, fp, tn, fn)

        has_both = np.any(y_true == 1) and np.any(y_true == 0)
        m['pr_auc'] = float(average_precision_score(y_true, scores)) if has_both else None
        m['pr_auc_benign'] = float(average_precision_score(1 - y_true, -scores)) if has_both else None
        m['roc_auc'] = float(roc_auc_score(y_true, scores)) if has_both else None

        per_attack = {}
        for tid_i, aname in enumerate(attack_table, start=1):
            mask = (y_true == 1) & (pkt_tids == tid_i)
            tot_a = int(np.sum(mask))
            if tot_a > 0:
                tp_a = int(np.sum(y_pred[mask] == 1))
                per_attack[aname] = {'tp': tp_a, 'fn': tot_a - tp_a, 'total': tot_a, 'recall': tp_a / float(tot_a)}
        m['macro_recall'] = (
            float(sum(v['recall'] for v in per_attack.values()) / len(per_attack)) if per_attack else None
        )
        m['per_attack'] = per_attack

        per_exit = {}
        for eb, ename in ((0, 'exit1'), (1, 'exit2'), (2, 'exit3')):
            em = exits == eb
            etot = int(np.sum(em))
            efp = int(np.sum(em & (y_true == 0) & (y_pred == 1)))
            etn = int(np.sum(em & (y_true == 0) & (y_pred == 0)))
            per_exit[ename] = {
                'total_packets': etot,
                'share_pct': float(etot / expected_n * 100.0) if expected_n else 0.0,
                'fp': efp,
                'tn': etn,
                'fpr': float(efp / (efp + etn)) if (efp + etn) else None,
            }

        # Flow / session SOC aggregation (`suppress_w1_w5_sustained_5pkt_50pct`)
        fl_any_tp = fl_any_fp = fl_any_tn = fl_any_fn = 0
        fl_soc_tp = fl_soc_fp = fl_soc_tn = fl_soc_fn = 0
        for tot_f, atk_f, al_f, post_al_f in flow_counts.values():
            is_atk = atk_f > 0
            p_any = al_f > 0
            p_soc = (post_al_f >= 5) and ((post_al_f / max(1, tot_f)) >= 0.5)
            if is_atk:
                fl_any_tp += int(p_any)
                fl_any_fn += int(not p_any)
                fl_soc_tp += int(p_soc)
                fl_soc_fn += int(not p_soc)
            else:
                fl_any_fp += int(p_any)
                fl_any_tn += int(not p_any)
                fl_soc_fp += int(p_soc)
                fl_soc_tn += int(not p_soc)

        tol_sweep = {}
        for tk, yl in tol_labels.items():
            t_tp = int(np.sum((yl == 1) & (y_pred == 1)))
            t_fp = int(np.sum((yl == 0) & (y_pred == 1)))
            t_tn = int(np.sum((yl == 0) & (y_pred == 0)))
            t_fn = int(np.sum((yl == 1) & (y_pred == 0)))
            tm = _cm_metrics(t_tp, t_fp, t_tn, t_fn)
            tm['benign_packets'] = t_fp + t_tn
            tm['attack_packets'] = t_tp + t_fn
            tol_sweep[tk] = tm

        ee_pkts = int(np.sum((exits == 0) | (exits == 1)))
        proc_s = float(summary.get('processing_seconds', wall))
        soc_5tuple = evaluate_all_soc_rules(soc_corr, soc_corr.flows.values(), benign_hours=None)
        results[cfg_name] = {
            'overall': m,
            'benign_quiet_gap': {
                'fp': quiet_fp, 'tn': quiet_tn,
                'fpr': float(quiet_fp / (quiet_fp + quiet_tn)) if (quiet_fp + quiet_tn) else None,
            },
            'benign_during_burst': {
                'fp': burst_fp, 'tn': burst_tn,
                'fpr': float(burst_fp / (burst_fp + burst_tn)) if (burst_fp + burst_tn) else None,
            },
            'per_exit': per_exit,
            'ee_pct': float(ee_pkts / expected_n * 100.0) if expected_n else 0.0,
            'session_any_alert': _cm_metrics(fl_any_tp, fl_any_fp, fl_any_tn, fl_any_fn),
            'session_soc_suppress_w1_w5_5pkt_50pct': _cm_metrics(fl_soc_tp, fl_soc_fp, fl_soc_tn, fl_soc_fn),
            'flow_5tuple_soc_causal_v2': soc_5tuple['rules']['causal_proto_rate_soc_v2'],
            'flow_5tuple_soc_causal_v2_online': soc_5tuple['rules']['causal_proto_rate_soc_v2_online'],
            'flow_5tuple_soc_all_rules': soc_5tuple,
            'time_tolerance_sweep': tol_sweep,
            'reference_updates': int(summary.get('reference_updates', 0)),
            'rollbacks': int(summary.get('rollbacks', 0)),
            'processing_seconds': round(proc_s, 4),
            'throughput_pkt_s': round(expected_n / max(1e-9, proc_s), 2),
            'peak_rss_mb': float(summary.get('peak_rss_mb', 0.0)),
        }
        print(
            f"  [{cfg_name}] F1={(m['f1'] or 0)*100:.3f}% Rec={(m['recall'] or 0)*100:.3f}% "
            f"FPR={(m['fpr'] or 0)*100:.3f}% QuietFPR={(results[cfg_name]['benign_quiet_gap']['fpr'] or 0)*100:.3f}% "
            f"BurstFPR={(results[cfg_name]['benign_during_burst']['fpr'] or 0)*100:.3f}% MCC={m['mcc']:.4f}",
            flush=True,
        )

    rep = {
        'schema': 'exp_1_3_eval_report_v1',
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'lock_verified': True,
        'lock_created_at_utc': lock_doc.get('created_at_utc'),
        'datalinks': lock_doc.get('datalinks'),
        'loopback_packets': int(lock_doc.get('loopback_packets', 0)),
        'same_ip_overlap_verified': bool(lock_doc.get('same_ip_overlap_verified', False)),
        'overlapping_lan_ips': lock_doc.get('overlapping_lan_ips', []),
        'total_packets': int(expected_n),
        'total_flows': int(lock_doc.get('total_flows', 0)),
        'benign_mqtt_logged_packets': int(lock_doc.get('benign_mqtt_logged_packets', 0)),
        'benign_background_packets': int(lock_doc.get('benign_background_packets', 0)),
        'attack_packets': int(lock_doc.get('attack_packets', 0)),
        'time_tolerance_seconds': float(time_tol),
        'feature_parity_same_iface': feat_parity,
        'configs': results,
    }
    json_p = out_dir / 'EXP_1_3_REPORT.json'
    md_p = out_dir / 'EXP_1_3_REPORT.md'
    json_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = [
        '# Exp 1.3 — Đánh giá cùng giao diện `wlan0 EN10MB` (Zero Loopback)',
        '',
        f"- **Thời điểm:** `{rep['created_at_utc']}` | **LOCK verified:** `{rep['lock_verified']}`",
        f"- **Datalinks:** `{rep['datalinks']}` | **Loopback packets:** `{rep['loopback_packets']}` | **Same-IP overlap:** `{rep['same_ip_overlap_verified']}` (`{rep['overlapping_lan_ips']}`)",
        f"- **Tổng gói:** `{rep['total_packets']:,}` (benign logged: `{rep['benign_mqtt_logged_packets']:,}`, background: `{rep['benign_background_packets']:,}`, attack: `{rep['attack_packets']:,}`)",
        '',
        '| Cấu hình | TP | FP | TN | FN | F1 | Rec | FPR | Quiet FPR | Burst FPR | MCC | EE% |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cname, r in results.items():
        ov = r['overall']
        qf = r['benign_quiet_gap']['fpr']
        bf = r['benign_during_burst']['fpr']
        lines.append(
            f"| `{cname}` | {ov['tp']:,} | {ov['fp']:,} | {ov['tn']:,} | {ov['fn']:,} "
            f"| {(ov['f1'] or 0)*100:.3f}% | {(ov['recall'] or 0)*100:.3f}% | {(ov['fpr'] or 0)*100:.3f}% "
            f"| {(qf or 0)*100:.3f}% | {(bf or 0)*100:.3f}% | {ov['mcc']:.4f} | {r['ee_pct']:.2f}% |"
        )
    md_p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[EXP 1.3 DONE] Saved {json_p} and {md_p}', flush=True)
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pcap', nargs='+', type=Path, required=True, help='EN10MB PCAP file(s) from wlan0')
    p.add_argument('--benign-5tuples', type=Path, required=True, help='benign_5tuples.json from run_exp_1_3_same_iface_lan.py')
    p.add_argument('--attack-log', type=Path, required=True, help='attack_log.csv from run_exp_1_3_same_iface_lan.py')
    p.add_argument('--lock-out', type=Path, required=True, help='Fresh directory for LOCK.json and labels')
    p.add_argument('--out', type=Path, required=True, help='Fresh directory for EXP_1_3_REPORT.{json,md}')
    p.add_argument('--time-tolerance', type=float, default=1.5)
    p.add_argument('--configs', nargs='+', choices=list(CONFIGS.keys()), default=list(CONFIGS.keys()))
    p.add_argument('--lock-only', action='store_true', help='Only execute Stage A (LOCK.json)')
    p.add_argument('--allow-non-en10mb', action='store_true', help='Debug override to allow non-EN10MB datalink')
    args = p.parse_args()

    lock_same_iface_dataset(
        args.pcap,
        args.benign_5tuples,
        args.attack_log,
        args.lock_out,
        time_tolerance=args.time_tolerance,
        allow_non_en10mb=args.allow_non_en10mb,
    )
    if args.lock_only:
        return 0
    eval_same_iface_dataset(
        args.lock_out,
        args.benign_5tuples,
        args.attack_log,
        args.out,
        selected_configs=args.configs,
        time_tol=args.time_tolerance,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
