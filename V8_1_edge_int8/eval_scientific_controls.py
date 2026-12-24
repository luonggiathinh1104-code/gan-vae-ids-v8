# -*- coding: utf-8 -*-
"""Factorial Scientific Controls on Pre-Locked `t4_blind_8h` (1,237,447 packets, Torch-free).

Addresses two reviewer methodology gaps WITHOUT modifying any frozen baseline or runtime hash:
  Control A — Protocol Guard Isolation (`--session-mode observe` vs `--session-mode guard`):
    Measures how much of `V8.5.2+T3 (1000/30s)` and `V8.5.3 (512/10s)` performance comes from
    the neural+AT core alone (raw physical 71 features, NO `error | behavior_bad` hard-veto,
    NO reassembled feature view) vs the full guarded pipeline.
  Control B — Windowing (`1000/30s`) + Label-Free Protocol-Cohort AT on `PlainAE (Q8_0)` & `PlainVAE (Q8_0)`:
    Gives plain baselines the exact same `min(1000 pkts, 30.0s)` causal buffer timing AND a
    strictly causal label-free MQTT protocol-cohort AT (6-block `[3 fit / 2 cal / 1 val]`,
    `q=0.996667*1.10`, `val_tail<=0.10`, Gen-1 anchor + `[0.95, 1.25]` anti-ratchet clamp),
    both WITHOUT (`observe`) and WITH (`+guard`) protocol hard-veto, for an apples-to-apples
    comparison against `GAN-VAE + AT`.

Outputs fresh `SCIENTIFIC_CONTROLS_REPORT.json` and `.md` to `--out` and removes temp CSVs.
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import csv
import datetime
import json
import math
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_t2_locked import verify_lock
from runtime.core.features import record, window_features
from runtime.io.packet_io import open_capture
from runtime.io.portable_io import load_portable
from runtime.protocol.mqtt_behavior import BehaviorScorer, ContextInspector
from t4_feature_extract import transform_71

def _default_lock_dir() -> Path:
    for cand in (
        EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked',
        EDGE_ROOT.parent / 'outputs' / 't4_blind_8h_data' / 'locked',
        EDGE_ROOT / 'outputs' / 't4_blind_8h_data' / 'locked',
    ):
        if (cand / 'LOCK.json').is_file():
            return cand
    return EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked'


DEFAULT_LOCK = _default_lock_dir()
DEFAULT_MODELS = EDGE_ROOT / 't4_baselines' / 'models_v2'
DEFAULT_RF_JSON = EDGE_ROOT / 'outputs' / 'review_fixes_20261222' / 'REVIEW_FIXES_RESULTS.json'
DEFAULT_V853_JSON = EDGE_ROOT / 'outputs' / 'v853_at_opt_verify' / 'V853_AT_OPT_VERIFY.json'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'scientific_controls_eval'


def _cm_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                pkt_tids: np.ndarray = None, attack_table: list = None) -> dict:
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
    out = {
        'total_packets': n,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'precision': float(prec), 'recall': float(rec),
        'f1': float(f1), 'fpr': float(fpr),
        'mcc': float(mcc), 'balanced_accuracy': float(bal),
    }
    if pkt_tids is not None and attack_table:
        per_atk = {}
        for tid_i, aname in enumerate(attack_table, start=1):
            m = yt & (pkt_tids == tid_i)
            tot_a = int(np.sum(m))
            if tot_a > 0:
                tp_a = int(np.sum(yp[m]))
                per_atk[aname] = {'tp': tp_a, 'fn': tot_a - tp_a, 'total': tot_a, 'recall': tp_a / float(tot_a)}
        if per_atk:
            out['per_attack'] = per_atk
            out['macro_recall_8'] = float(sum(v['recall'] for v in per_atk.values()) / len(per_atk))
    return out


def _run_observe_variant(pcap_paths: list, y_true: np.ndarray, pkt_tids: np.ndarray,
                         attack_table: list, max_pkts: int, max_wait: float, at_v2: bool) -> dict:
    """Run EarlyDiverseIDS + Conformal EEFP + TargetReference/MediaTarget AT in-process
    with `session_mode='observe'` (raw physical 71 features, NO reassembled view,
    NO `error | behavior_bad` hard-veto, and NO `protocol_profiles` / `session_quality`
    FP overrides). Isolates the pure neural + AT core against the full `guard` pipeline.
    """
    os.environ['V8_PRECISION'] = 'int8_ptq_mixed'
    os.environ['V8_ORT_THREADS'] = '1'
    from runtime.early_exit.early_diverse import EarlyDiverseIDS
    from runtime.io.session_stream import SessionBuffer

    engine = EarlyDiverseIDS(adaptation=True, eefp_enabled=True, conformal_eefp=True)
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = True
    stream = SessionBuffer(
        engine=engine,
        max_packets=max_pkts,
        max_wait_seconds=max_wait,
        session_mode='observe',
        early_session_alerts=True,
        early_probe_policy='event',
        adaptive_behavior=True,
        at_v2=at_v2,
    )
    # Disable protocol-profile & session-quality FP suppression overrides for pure neural+AT isolation
    stream.protocol_profiles.predict = lambda ids, now: (
        np.zeros(len(ids), dtype=bool),
        np.ones(len(ids), dtype=np.float64),
        [''] * len(ids),
    )
    stream.session_quality.predict = lambda ids: (
        np.zeros(len(ids), dtype=bool),
        np.ones(len(ids), dtype=np.float64),
    )

    y_pred = np.zeros(len(y_true), dtype=np.uint8)
    emitted = 0
    ref_updates = 0
    rollbacks = 0
    early_exit_pkts = 0
    watermark = 0.0
    next_id = 0

    def _consume(ev):
        nonlocal emitted, ref_updates, rollbacks, early_exit_pkts
        if not ev:
            return
        res = ev['result']
        pkts = ev['packets']
        atk = np.asarray(res['attack'], dtype=np.uint8)
        for pinfo, a in zip(pkts, atk):
            pid = int(pinfo['packet_index'])
            y_pred[pid] = int(a)
        emitted += len(pkts)
        tr = res.get('target_reference') or {}
        mt = res.get('media_target_reference') or {}
        ref_updates += int(bool(tr.get('deployments_for_next_window'))) + int(bool(mt.get('deploy_for_next_window')))
        if res.get('rollback'):
            rollbacks += 1
        kinds = res.get('last_scorer_kind')
        if kinds is None:
            kinds = getattr(engine, 'last_scorer_kind', None)
        if kinds is not None:
            for k in kinds:
                ks = str(k)
                if ks.startswith('eefp_exit1') or ks.startswith('eefp_exit2') or ks.startswith('diversity_early') or ks == 'mqtt_quality_predecoder':
                    early_exit_pkts += 1

    t0 = time.perf_counter()
    for p in pcap_paths:
        with p.open('rb') as src:
            link, packets, _ = open_capture(src)
            for ts, pkt in packets:
                clock = max(watermark, float(ts))
                watermark = clock
                for ev in stream.push_packet(pkt, link, next_id, clock):
                    _consume(ev)
                next_id += 1
    _consume(stream.finish_input())
    wall_s = time.perf_counter() - t0
    if emitted != len(y_true) or next_id != len(y_true):
        raise RuntimeError(f'Row mismatch in observe run: emitted={emitted}, next_id={next_id}, expected={len(y_true)}')

    m = _cm_metrics(y_true, y_pred, pkt_tids, attack_table)
    m['processing_seconds'] = round(float(wall_s), 2)
    m['throughput_pkt_s'] = round(float(len(y_true) / max(1e-9, wall_s)), 1)
    m['reference_updates'] = int(ref_updates)
    m['rollbacks'] = int(rollbacks)
    m['early_exit_rate'] = float(early_exit_pkts) / max(1, len(y_true))
    return m


def _make_ort_sess(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=['CPUExecutionProvider'])


def _eval_plain_models_with_cohort_at(pcap_paths: list, y_true: np.ndarray, pkt_tids: np.ndarray,
                                      attack_table: list, models_dir: Path) -> dict:
    """Single causal stream pass over locked PCAPs using min(1000 pkts, 30.0s) windows.

    Computes raw physical 71 features, label-free MQTT clean-cohort mask (matching
    `TargetReference._collect_members`), and adaptive-behavior guard flag (matching
    `session_stream.py`), then evaluates `ae_q8_0` and `vae_q8_0` under:
      1. static_1000_30s
      2. protocol_cohort_at_observe  (causal 6-block cohort AT, NO hard-veto)
      3. protocol_cohort_at_plus_guard (causal 6-block cohort AT + protocol hard-veto)
    """
    manifest = json.loads((models_dir / 'T4_MODELS_MANIFEST.json').read_text(encoding='utf-8'))
    spec_map = {m['name']: m for m in manifest['models']}
    norm = load_portable(models_dir / manifest['normalizer_file'])['benign_edge']

    models = {}
    for mname in ('ae_q8_0', 'vae_q8_0'):
        sp = spec_map[mname]
        sess = _make_ort_sess(models_dir / sp['files'][0])
        models[mname] = {
            'sess': sess,
            'inp': sess.get_inputs()[0].name,
            'out': sess.get_outputs()[0].name,
            'init_thr': float(sp['threshold']),
            'pred_static': np.empty(len(y_true), dtype=np.uint8),
            'pred_cat_obs': np.empty(len(y_true), dtype=np.uint8),
            'pred_cat_grd': np.empty(len(y_true), dtype=np.uint8),
            'pred_rcat_obs': np.empty(len(y_true), dtype=np.uint8),
            'pred_rcat_grd': np.empty(len(y_true), dtype=np.uint8),
            'blocks': deque(maxlen=6),
            'active_thr': None,
            'anchor_thr': None,
            'last_fit': -100,
            'ref_updates': 0,
            'rejections': 0,
        }

    inspector = ContextInspector()
    inspector.adaptive_behavior = True
    scorer = BehaviorScorer()
    max_pkts = 1000
    max_wait = 30.0
    watermark = 0.0
    pending = []
    next_id = 0
    win_idx = 0

    def _flush(now: float):
        nonlocal next_id, win_idx
        if not pending:
            return
        win_idx += 1
        n = len(pending)
        ids = [p[3] for p in pending]
        first_pid = ids[0]
        raw_list = [p[0] for p in pending]
        raw_arr = np.asarray(raw_list, dtype=np.float32)
        phys = window_features(raw_list, [p[1] for p in pending], [p[2] for p in pending])
        Z = transform_71(phys, norm)

        # Adaptive behavior & protocol guard flags (mirrors session_stream.py)
        beh_scores = scorer.score_pending(inspector, ids)
        beh_bad = beh_scores > 1.0
        obs_list = [inspector.records.get(pid, {}) for pid in ids]
        err = np.asarray([bool(o.get('error', False)) for o in obs_list], dtype=bool)
        cohort = np.zeros(n, dtype=bool)

        for j, (pid, o) in enumerate(zip(ids, obs_list)):
            sid = o.get('session_id')
            b = inspector.behavior_sessions.get(sid, {}) if sid else {}
            if sid:
                burst_anom, _ = inspector.burst_session_anomaly(sid, now)
                if burst_anom:
                    beh_bad[j] = True
                    continue
            first_ts = b['first'] if b.get('first') is not None else now
            last_ts = b['last'] if b.get('last') is not None else first_ts
            active_elapsed = max(0.0, last_ts - first_ts)
            has_hs = bool(b.get('version') in (3, 4) and b.get('connect') and b.get('accepted') and b.get('publish') and b.get('message_count', 0) >= 3 and b.get('client_messages', 0) >= 2 and b.get('server_messages', 0) >= 1)
            mid_ok = bool(b.get('version') in (None, 3, 4) and b.get('publish') and b.get('message_count', 0) >= 10 and b.get('client_messages', 0) >= 3 and b.get('server_messages', 0) >= 3)
            mid_qos0 = bool(
                b.get('version') in (None, 3, 4)
                and not b.get('connect', False) and not b.get('syn_seen', False) and not b.get('closed', False)
                and b.get('publish', False) and b.get('message_count', 0) >= 3 and b.get('client_messages', 0) >= 3
                and active_elapsed >= 2.0 and (b.get('message_count', 0) / max(1.0, active_elapsed)) <= 20.0
                and inspector.semantic.get(sid, {}).get('wildcard_filters', 0) == 0
            )
            clean_state = (not b.get('closed', False)) or bool(b.get('disconnect', False))
            in_risk = bool(inspector.risk(sid, now)) if sid else False
            core_ok = bool(inspector.core_allowed(pid, now))

            if beh_bad[j] and (not o.get('error', False)) and o.get('status') in ('mqtt_valid', 'tcp_control_no_payload') and sid and (not in_risk):
                if b.get('version') in (3, 4) or ((mid_ok or mid_qos0) and b.get('version') in (None, 3, 4)):
                    if (has_hs or mid_ok or mid_qos0) and clean_state:
                        if b.get('message_count', 0) / max(1.0, now - b.get('first', now)) <= 20.0:
                            if inspector.semantic.get(sid, {}).get('wildcard_filters', 0) == 0:
                                beh_bad[j] = False

            if (not err[j]) and (not beh_bad[j]) and raw_arr[j, 26] > 0 and core_ok and (not in_risk):
                if o.get('status') in ('mqtt_valid', 'tcp_control_no_payload') and clean_state and b.get('group'):
                    if has_hs or mid_ok or mid_qos0:
                        if mid_qos0 or (b.get('message_count', 0) / max(1.0, now - b.get('first', now)) <= 20.0):
                            cohort[j] = True

        guard_bad = err | beh_bad
        is_mqtt = raw_arr[:, 26] > 0

        for m in models.values():
            sc = m['sess'].run([m['out']], {m['inp']: Z})[0].reshape(-1).astype(np.float64)
            init_thr = m['init_thr']
            cur_thr = m['active_thr'] if m['active_thr'] is not None else init_thr
            # STRICTLY CAUSAL predictions using PREVIOUS window's active threshold
            p_st = (sc >= init_thr).astype(np.uint8)
            p_co = (sc >= cur_thr).astype(np.uint8)
            p_cg = (p_co | guard_bad.astype(np.uint8)).astype(np.uint8)
            # Protocol-routed fair AT: apply MQTT-cohort-adapted threshold ONLY to MQTT packets
            eff_thr = np.where(is_mqtt, cur_thr, init_thr)
            p_rco = (sc >= eff_thr).astype(np.uint8)
            p_rcg = (p_rco | guard_bad.astype(np.uint8)).astype(np.uint8)
            sl = slice(first_pid, first_pid + n)
            m['pred_static'][sl] = p_st
            m['pred_cat_obs'][sl] = p_co
            m['pred_cat_grd'][sl] = p_cg
            m['pred_rcat_obs'][sl] = p_rco
            m['pred_rcat_grd'][sl] = p_rcg

            # Post-decision label-free cohort collection & 6-block disjoint AT fit
            if np.any(cohort):
                c_sc = sc[cohort]
                src_alarm_mass = float(np.mean(c_sc >= init_thr))
                if src_alarm_mass >= 0.50:
                    elig = c_sc if m['active_thr'] is None else c_sc[c_sc <= cur_thr * 1.15]
                    if len(elig) >= 16:
                        if len(elig) > 128:
                            pick = np.linspace(0, len(elig) - 1, 128, dtype=int)
                            elig = elig[pick]
                        m['blocks'].append(elig.copy())
                if len(m['blocks']) == 6 and (win_idx - m['last_fit']) >= 32:
                    blks = list(m['blocks'])
                    cal = np.concatenate(blks[3:5])
                    val = np.concatenate(blks[5:])
                    if len(cal) >= 32 and len(val) >= 16:
                        cand = max(float(np.quantile(cal, 0.996667, method='higher')) * 1.10, 1e-5)
                        outside = float(np.mean(val > cand))
                        if outside <= 0.10:
                            if m['anchor_thr'] is None:
                                m['anchor_thr'] = cand
                                new_thr = cand
                            else:
                                new_thr = min(cand, cur_thr * 1.25)
                                floor_t = max(cur_thr * 0.98, m['anchor_thr'] * 0.95)
                                new_thr = max(new_thr, floor_t)
                            m['active_thr'] = new_thr
                            m['last_fit'] = win_idx
                            m['ref_updates'] += 1
                        else:
                            m['last_fit'] = win_idx
                            m['rejections'] += 1

        pending.clear()

    t0 = time.perf_counter()
    for p in pcap_paths:
        with p.open('rb') as src:
            link, packets, _ = open_capture(src)
            for ts, pkt in packets:
                clock = max(watermark, float(ts))
                watermark = clock
                if pending and clock >= (pending[0][4] + max_wait):
                    _flush(pending[0][4] + max_wait)
                inspector.observe(pkt, link, next_id, clock)
                raw, flow, direction = record(pkt, link)
                pending.append((raw, flow, direction, next_id, clock))
                next_id += 1
                if len(pending) >= max_pkts:
                    _flush(clock)
    _flush(watermark)
    elapsed = time.perf_counter() - t0
    if next_id != len(y_true):
        raise RuntimeError(f'Stream packet count mismatch: {next_id} != {len(y_true)}')

    out = {'stream_seconds': round(elapsed, 2), 'windows': int(win_idx), 'models': {}}
    for mname, m in models.items():
        out['models'][mname] = {
            'threshold_init': m['init_thr'],
            'threshold_final': float(m['active_thr'] if m['active_thr'] is not None else m['init_thr']),
            'ref_updates': int(m['ref_updates']),
            'rejections': int(m['rejections']),
            'static_1000_30s': _cm_metrics(y_true, m['pred_static'], pkt_tids, attack_table),
            'protocol_cohort_at_observe': _cm_metrics(y_true, m['pred_cat_obs'], pkt_tids, attack_table),
            'protocol_cohort_at_plus_guard': _cm_metrics(y_true, m['pred_cat_grd'], pkt_tids, attack_table),
            'protocol_routed_cohort_at_observe': _cm_metrics(y_true, m['pred_rcat_obs'], pkt_tids, attack_table),
            'protocol_routed_cohort_at_plus_guard': _cm_metrics(y_true, m['pred_rcat_grd'], pkt_tids, attack_table),
        }
    return out


def _write_md(rep: dict, md_path: Path):
    lines = [
        '# Đối chứng Tách biến Khoa học trên `t4_blind_8h` (`1,237,447` gói)',
        '',
        f"- **Thời điểm:** `{rep['created_at_utc']}` | **LOCK SHA verified:** `{rep['lock_verified']}`",
        '- **Giao thức:** `ort_threads=1`, cùng PCAP khóa trước, không dùng nhãn tấn công khi thích nghi.',
        '',
        '## 1. Control A — Tách đóng góp của cổng giao thức (`observe` vs `guard`)',
        '',
        '| Cấu hình | Chế độ | TP | FP | TN | FN | F1 | Rec | FPR | MCC | MacRec(8) | Ref Upd |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for lbl, r in rep['control_a_rows']:
        lines.append(
            f"| `{lbl}` | `{r['session_mode']}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
            f"| {r['f1']*100:.3f}% | {r['recall']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} "
            f"| {r.get('macro_recall_8', 0)*100:.3f}% | {r.get('reference_updates', 'N/A')} |"
        )
    lines.extend([
        '',
        '## 2. Control B — Cùng cửa sổ `1000/30s` + Protocol-Cohort AT không nhãn cho `PlainAE` / `PlainVAE` (`Q8_0 W8A32`)',
        '',
        '| Mô hình | Chế độ | TP | FP | TN | FN | F1 | Rec | FPR | MCC | MacRec(8) | Ref Upd |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for mname, md in rep['control_b']['models'].items():
        for mode in (
            'static_1000_30s',
            'protocol_cohort_at_observe',
            'protocol_cohort_at_plus_guard',
            'protocol_routed_cohort_at_observe',
            'protocol_routed_cohort_at_plus_guard',
        ):
            r = md[mode]
            ru = md['ref_updates'] if mode != 'static_1000_30s' else 0
            lines.append(
                f"| `{mname}` | `{mode}` | {r['tp']:,} | {r['fp']:,} | {r['tn']:,} | {r['fn']:,} "
                f"| {r['f1']*100:.3f}% | {r['recall']*100:.3f}% | {r['fpr']*100:.3f}% | {r['mcc']:.4f} "
                f"| {r.get('macro_recall_8', 0)*100:.3f}% | {ru} |"
            )
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock-dir', type=Path, default=DEFAULT_LOCK)
    p.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS)
    p.add_argument('--rf-json', type=Path, default=DEFAULT_RF_JSON)
    p.add_argument('--v853-json', type=Path, default=DEFAULT_V853_JSON)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    no_freeze = args.out / '_no_freeze_marker.json'
    lock = verify_lock(args.lock_dir, None)
    pcap_paths = [Path(e['file']) for e in lock['inputs_pcaps']]
    y_true = np.frombuffer((args.lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8)
    pkt_tids = np.frombuffer((args.lock_dir / 'packet_type_ids.u8').read_bytes(), dtype=np.uint8)
    attack_table = list(lock['attack_type_table'])

    # Control A: observe (no protocol guard/override, raw physical 71 features) vs guard
    print('[CTRL-A] Running V8.5.2+T3 Q8_0 (1000/30s) in-process observe (no protocol guard)...', flush=True)
    obs_v852 = _run_observe_variant(pcap_paths, y_true, pkt_tids, attack_table, 1000, 30.0, False)
    obs_v852['session_mode'] = 'observe_neural_at'

    print('[CTRL-A] Running V8.5.3 Q8_0 (512/10s --at-v2) in-process observe (no protocol guard)...', flush=True)
    obs_v853 = _run_observe_variant(pcap_paths, y_true, pkt_tids, attack_table, 512, 10.0, True)
    obs_v853['session_mode'] = 'observe_neural_at'

    rf_doc = json.loads(args.rf_json.read_text(encoding='utf-8'))
    v853_doc = json.loads(args.v853_json.read_text(encoding='utf-8'))
    grd_v852 = dict(rf_doc['t4_blind_8h_ablation']['t3_conformal_q8_0'])
    grd_v852['total_packets'] = int(len(y_true))
    grd_v852['session_mode'] = 'guard'
    grd_v853 = dict(v853_doc['t4_blind_8h_v853_q8_0'])
    grd_v853['session_mode'] = 'guard'

    ctrl_a_rows = [
        ('V8.5.2+T3 Q8_0 (1000/30s)', obs_v852),
        ('V8.5.2+T3 Q8_0 (1000/30s)', grd_v852),
        ('V8.5.3 Q8_0 (512/10s --at-v2)', obs_v853),
        ('V8.5.3 Q8_0 (512/10s --at-v2)', grd_v853),
    ]
    for lbl, r in ctrl_a_rows:
        print(f"  [{lbl} | {r['session_mode']}] F1={r['f1']*100:.3f}% Rec={r['recall']*100:.3f}% FPR={r['fpr']*100:.3f}% MCC={r['mcc']:.4f}", flush=True)

    # Control B: PlainAE & PlainVAE (Q8_0) on 1000/30s causal buffer + Protocol-Cohort AT
    print('[CTRL-B] Running PlainAE/PlainVAE (Q8_0) on 1000/30s causal windows + Protocol-Cohort AT...', flush=True)
    ctrl_b = _eval_plain_models_with_cohort_at(pcap_paths, y_true, pkt_tids, attack_table, args.models_dir)
    for mname, md in ctrl_b['models'].items():
        for mode in (
            'static_1000_30s',
            'protocol_cohort_at_observe',
            'protocol_cohort_at_plus_guard',
            'protocol_routed_cohort_at_observe',
            'protocol_routed_cohort_at_plus_guard',
        ):
            r = md[mode]
            print(f"  [{mname} | {mode}] F1={r['f1']*100:.3f}% Rec={r['recall']*100:.3f}% FPR={r['fpr']*100:.3f}% MCC={r['mcc']:.4f} MacRec={r.get('macro_recall_8', 0)*100:.2f}% (upd={md['ref_updates']})", flush=True)

    rep = {
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'lock_verified': True,
        'total_packets': int(len(y_true)),
        'control_a_rows': ctrl_a_rows,
        'control_b': ctrl_b,
        'note': (
            'Protocol-Cohort AT gives plain baselines the same 1000/30s causal windows and label-free '
            'MQTT clean-cohort selection as TargetReference; univariate threshold adaptation only (no '
            'Mahalanobis/KNN re-fit). Original `protocol_cohort_at_*` applies the MQTT-adapted scalar '
            'threshold globally to all protocols (causing UDP/non-MQTT FN spike). Fair '
            '`protocol_routed_cohort_at_*` applies the MQTT-adapted threshold ONLY when raw_arr[:,26] > 0 '
            '(MQTT packets) and keeps source `init_thr` for non-MQTT packets.'
        ),
    }
    json_p = args.out / 'SCIENTIFIC_CONTROLS_REPORT.json'
    md_p = args.out / 'SCIENTIFIC_CONTROLS_REPORT.md'
    json_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_md(rep, md_p)
    print(f'[DONE] Wrote {json_p} and {md_p}', flush=True)


if __name__ == '__main__':
    main()
