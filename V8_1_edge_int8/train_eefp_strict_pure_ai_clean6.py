# -*- coding: utf-8 -*-
"""Train & Calibrate Clean-6Split EEFP strictly under Strict Pure-AI (0 attack rules + 0 benign helpers).

Resolves the commit `265eff6` provenance critique completely:
  - Keeps base GAN-VAE weights (`vae_encoder`, `vae_decoder`, `diversity_head`,
    `threshold=1.0517051765`, `divisors[0]=0.001545`) 100% FROZEN and untouched.
  - Keeps legacy EEFP artifacts (`runtime/artifacts/eefp_conformal.pkl` and
    `runtime/models/*/eefp_exit{1,2}_conformal.onnx`) 100% untouched.
  - Re-collects a FRESH 140,000-row unlabeled dev cache under `pure_ai=True` AND
    `strict_pure_ai=True` (`512/10s`, `--at-v2`, `--adaptive-behavior`, `fp32`,
    `ort_threads=1`) on the exact 9 packet-disjoint `DEFAULT_DEV_STREAMS`
    (0% test overlap, 0 GothX packets, 0 attack labels).
  - Enforces hard assertions that:
        definite_attack.sum() == 0
        max(abs(X[:, idx])) == 0.0 for ('unsupported', 'behavior_bad', 'protocol_error')
        0 forbidden attack-rule or benign-helper scorer rows across all windows.
  - Applies strictly pairwise-disjoint 6-split chronological partitioning:
        00..45% (63,000): mlp_train
        45..58% (18,200): early_stop_val (early stopping ONLY)
        58..70% (16,800; 9,600 benign_cal): conformal_cal (s_cal ONLY)
        70..82% (16,800): ltt_exit1_cal (delta_1 = delta / 2 = 0.025)
        82..92% (14,000): ltt_exit2_cal (frozen Exit 1 -> unresolved, delta_2 = 0.025)
        92..100% (11,200): dev_audit_holdout (untouched audit slice)
  - Exports versioned FP32 & Q8_0 (W8A32) ONNX heads + `eefp_conformal_strict_pure_ai.pkl`
    into `--out/artifact/` (and installs to `runtime/artifacts/eefp_strict_pure_ai/`
    when `--install-runtime` is passed).
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import collections
import datetime
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from quantize_q8_0 import convert_model_to_q8_0
from runtime.early_exit.conformal_eefp import (
    conformal_pvalues,
    consistency_to_uncertainty_score,
    ltt_calibrate_two_thresholds,
    statistical_reserved_count,
)
from runtime.early_exit.early_diverse import EarlyDiverseIDS
from runtime.early_exit.eefp_predictor import EXIT2_FEATURE_NAMES, FEATURE_NAMES, _sigmoid
from runtime.io.packet_io import open_capture
from runtime.io.portable_io import save_portable
from runtime.io.session_stream import SessionBuffer
from train_conformal_eefp import DEFAULT_DEV_STREAMS, sha256_file, train_consistency_mlp

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'eefp_strict_pure_ai_clean6'
ARTIFACT_VERSION = 'T3-Clean-6Split-WinDisjoint-StrictPureAI-20261227'
RULE_FEATURE_COLS = ('unsupported', 'behavior_bad', 'protocol_error')
FORBIDDEN_ATTACK_SCORERS = {'mqtt_behavior_context', 'risk_control_calibrated', 'diversity_mqtt_recheck'}
BENIGN_HELPER_EXACT = {'session_quality_packet_control', 'empty_push_source', 'rtp_prior_reference'}

SLICE_BOUNDS = (0.00, 0.45, 0.58, 0.70, 0.82, 0.92, 1.00)
SLICE_NAMES = (
    'mlp_train',
    'early_stop_val',
    'conformal_cal',
    'ltt_exit1_cal',
    'ltt_exit2_cal',
    'dev_audit_holdout',
)
EPSILONS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
ALPHA_GRID = [0.005, 0.01, 0.02, 0.05, 0.10]


def _is_benign_helper_scorer(sc: str) -> bool:
    return sc in BENIGN_HELPER_EXACT or (sc.startswith('benign_') and sc.endswith('_profile'))


def collect_strict_pure_ai_dev_cache(specs, cache_path: Path, force_recollect: bool = False) -> tuple:
    if cache_path.is_file() and not force_recollect:
        print(f'[STRICT-EEFP] Loading cached Strict Pure-AI dev traces from {cache_path}', flush=True)
        return dict(np.load(cache_path, allow_pickle=False)), None

    os.environ['V8_PRECISION'] = 'fp32'
    os.environ['V8_ORT_THREADS'] = '1'
    engine = EarlyDiverseIDS(
        adaptation=True,
        eefp_enabled=False,
        seed=20261102,
        pure_ai=True,
        strict_pure_ai=True,
    )
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = True
    engine.collect_eefp_records = True
    engine.adaptive_behavior = True

    stream = SessionBuffer(
        engine,
        max_packets=512,
        max_wait_seconds=10.0,
        session_mode='guard',
        early_session_alerts=True,
        early_probe_policy='event',
        adaptive_behavior=True,
        at_v2=True,
        pure_ai=True,
        strict_pure_ai=True,
    )

    cols = {k: [] for k in [
        'X', 'X2', 'y1', 'y2', 'y3', 'score1', 'score2',
        'exit3_rescuable', 'own_risk', 'definite_attack', 'definite_normal',
        'core_allowed', 'media_eligible', 'normal_ok', 'is_benign_cal',
        'win_in_stream', 'split_tag',
    ]}
    scorer_counts = collections.Counter()
    windows_total = 0
    windows_pure_true = 0
    windows_strict_true = 0
    next_id = 0
    clock_base = 0.0
    t_all = time.perf_counter()

    def _tally_ev(ev):
        nonlocal windows_total, windows_pure_true, windows_strict_true
        if ev is None:
            return
        res = ev['result']
        windows_total += 1
        if res.get('pure_ai') is True:
            windows_pure_true += 1
        if res.get('strict_pure_ai') is True:
            windows_strict_true += 1
        for sr in res.get('session_records', ()):
            scorer_counts[sr['scorer']] += 1

    for fi, (pcap_path, stream_role, skip_n, limit_n, name) in enumerate(specs):
        if not pcap_path.is_file():
            raise FileNotFoundError(f'Missing dev PCAP: {pcap_path}')
        t0 = time.perf_counter()
        engine.collected_windows.clear()
        first_ts = None
        seen = 0
        local = 0
        with pcap_path.open('rb') as src:
            link, packets, _ = open_capture(src)
            for ts, packet in packets:
                if seen < skip_n:
                    seen += 1
                    continue
                if limit_n and local >= limit_n:
                    break
                if first_ts is None:
                    first_ts = float(ts)
                clock = max(stream.watermark, clock_base + max(0.0, float(ts) - first_ts))
                meta = dict(file_index=fi, local_packet_index=local, epoch_time=float(ts))
                for ev in stream.push_packet(packet, link, next_id, clock, meta):
                    _tally_ev(ev)
                next_id += 1
                local += 1
                seen += 1
        _tally_ev(stream.finish_input())
        clock_base = stream.watermark + 1.0

        if not engine.collected_windows:
            continue

        X_f = np.concatenate([w['features'] for w in engine.collected_windows], axis=0)
        X2_f = np.concatenate([w['features2'] for w in engine.collected_windows], axis=0)
        y1_f = np.concatenate([w['y1'] for w in engine.collected_windows], axis=0)
        y2_f = np.concatenate([w['y2'] for w in engine.collected_windows], axis=0)
        y3_f = np.concatenate([w['y3'] for w in engine.collected_windows], axis=0)
        s1_f = np.concatenate([w['score1'] for w in engine.collected_windows], axis=0)
        s2_f = np.concatenate([w['score2'] for w in engine.collected_windows], axis=0)
        ex3_f = np.concatenate([w['exit3_rescuable'] for w in engine.collected_windows], axis=0)
        own_f = np.concatenate([w['own_risk'] for w in engine.collected_windows], axis=0)
        da_f = np.concatenate([w['definite_attack'] for w in engine.collected_windows], axis=0)
        dn_f = np.concatenate([w['definite_normal'] for w in engine.collected_windows], axis=0)
        ca_f = np.concatenate([w['core_allowed'] for w in engine.collected_windows], axis=0)
        me_f = np.concatenate([w['media_eligible'] for w in engine.collected_windows], axis=0)
        no_f = np.concatenate([w['normal_ok'] for w in engine.collected_windows], axis=0)
        win_f = np.concatenate([np.full(len(w['y1']), wi, dtype=np.int32) for wi, w in enumerate(engine.collected_windows)])

        n_rows = len(X_f)
        b_flag = np.full(n_rows, int(stream_role == 'benign_cal'), dtype=np.uint8)
        sp_f = np.zeros(n_rows, dtype=np.uint8)
        c1 = int(n_rows * 0.60)
        c2 = int(n_rows * 0.80)
        if stream_role == 'benign_cal':
            sp_f[c1:c2] = 1
            sp_f[c2:] = 2
        else:
            sp_f[c2:] = 2

        for key, arr in [
            ('X', X_f), ('X2', X2_f), ('y1', y1_f), ('y2', y2_f), ('y3', y3_f),
            ('score1', s1_f), ('score2', s2_f), ('exit3_rescuable', ex3_f),
            ('own_risk', own_f), ('definite_attack', da_f), ('definite_normal', dn_f),
            ('core_allowed', ca_f), ('media_eligible', me_f), ('normal_ok', no_f),
            ('is_benign_cal', b_flag), ('win_in_stream', win_f), ('split_tag', sp_f),
        ]:
            cols[key].append(arr)

        dt = time.perf_counter() - t0
        print(
            f'[STRICT-EEFP] Collected {name} ({stream_role}): {n_rows:,} pkts in {dt:.1f}s | '
            f'def_atk={int(da_f.sum())} | agree(y1,y3)={(y1_f == y3_f).mean():.4f} agree(y2,y3)={(y2_f == y3_f).mean():.4f}',
            flush=True,
        )

    data = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **data)

    forbid_atk = sum(scorer_counts.get(s, 0) for s in FORBIDDEN_ATTACK_SCORERS)
    forbid_ben = sum(cnt for sc, cnt in scorer_counts.items() if _is_benign_helper_scorer(sc))
    collect_diag = {
        'collect_seconds': round(time.perf_counter() - t_all, 2),
        'windows_total': int(windows_total),
        'windows_pure_ai_true': int(windows_pure_true),
        'windows_strict_pure_ai_true': int(windows_strict_true),
        'forbidden_attack_rule_rows': int(forbid_atk),
        'forbidden_benign_helper_rows': int(forbid_ben),
        'scorer_counts': dict(scorer_counts.most_common()),
        'window_config': '512/10s+at_v2+adaptive_behavior+fp32+ort_threads=1',
    }
    print(f'[STRICT-EEFP] Saved fresh cache ({len(data["X"]):,} rows) -> {cache_path} in {collect_diag["collect_seconds"]}s', flush=True)
    return data, collect_diag


def _build_6_slices(win_in_stream: np.ndarray, is_benign_cal: np.ndarray) -> tuple:
    """Whole-window chronological 6-split partitioning (0 shared windows across boundaries)."""
    starts = [i for i in range(len(win_in_stream)) if i == 0 or win_in_stream[i] < win_in_stream[i - 1]]
    lens = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)] + [len(win_in_stream) - starts[-1]]
    expected_lens = [int(s[3]) for s in DEFAULT_DEV_STREAMS]
    expected_ben = [int(s[1] == 'benign_cal') for s in DEFAULT_DEV_STREAMS]
    actual_ben = [int(is_benign_cal[s]) for s in starts]
    if lens != expected_lens:
        raise RuntimeError(f'Stream length mismatch: got {lens}, expected {expected_lens}')
    if actual_ben != expected_ben:
        raise RuntimeError(f'Stream benign_cal flag mismatch: got {actual_ben}, expected {expected_ben}')

    slice_id = np.full(len(win_in_stream), 255, dtype=np.uint8)
    per_stream_win_counts = []
    per_boundary_shared = {f'{SLICE_NAMES[b]}->{SLICE_NAMES[b + 1]}': 0 for b in range(5)}
    stream_summary = []
    for k, (st, ln) in enumerate(zip(starts, lens)):
        seg_w = win_in_stream[st: st + ln]
        u_wins = np.unique(seg_w)
        n_w = len(u_wins)
        if n_w < 6:
            raise RuntimeError(f'Stream {DEFAULT_DEV_STREAMS[k][4]} has only {n_w} windows (< 6)')
        w_cuts = [int(round(n_w * f)) for f in SLICE_BOUNDS]
        w_cuts[0] = 0
        w_cuts[-1] = n_w
        # Ensure each slice gets at least 1 whole window
        for sid in range(6):
            if w_cuts[sid + 1] <= w_cuts[sid]:
                w_cuts[sid + 1] = min(n_w, w_cuts[sid] + 1)
        for sid in range(5, -1, -1):
            if w_cuts[sid] >= w_cuts[sid + 1]:
                w_cuts[sid] = max(0, w_cuts[sid + 1] - 1)
        w_to_slice = {}
        win_cnts = []
        for sid in range(6):
            ws = u_wins[w_cuts[sid]: w_cuts[sid + 1]]
            win_cnts.append(int(len(ws)))
            for wv in ws:
                w_to_slice[int(wv)] = sid
        seg_sids = np.asarray([w_to_slice[int(wv)] for wv in seg_w], dtype=np.uint8)
        slice_id[st: st + ln] = seg_sids
        # Verify 0 shared windows across every boundary inside this stream
        for b in range(5):
            wa = set(int(v) for v in seg_w[seg_sids == b])
            wb = set(int(v) for v in seg_w[seg_sids == (b + 1)])
            sh = len(wa & wb)
            per_boundary_shared[f'{SLICE_NAMES[b]}->{SLICE_NAMES[b + 1]}'] += sh
        per_stream_win_counts.append({
            'name': DEFAULT_DEV_STREAMS[k][4],
            'role': DEFAULT_DEV_STREAMS[k][1],
            'total_windows': int(n_w),
            'slice_window_counts': {SLICE_NAMES[sid]: win_cnts[sid] for sid in range(6)},
        })
        stream_summary.append({
            'name': DEFAULT_DEV_STREAMS[k][4],
            'role': DEFAULT_DEV_STREAMS[k][1],
            'start': st,
            'length': ln,
            'total_windows': int(n_w),
        })

    if np.any(slice_id >= 6):
        raise RuntimeError('Unassigned rows found in whole-window 6-split partitioning')

    masks = [slice_id == sid for sid in range(6)]
    for i in range(6):
        for j in range(i + 1, 6):
            ov = int(np.sum(masks[i] & masks[j]))
            if ov != 0:
                raise RuntimeError(f'Slice row overlap detected between {i} and {j}: {ov}')
    if int(sum(int(m.sum()) for m in masks)) != len(win_in_stream):
        raise RuntimeError('Whole-window 6-split union does not equal total rows')
    shared_total = int(sum(per_boundary_shared.values()))
    if shared_total != 0:
        raise RuntimeError(f'Whole-window disjointness violated: shared_windows_total={shared_total}')

    win_meta = {
        'window_disjoint': True,
        'shared_windows_total': shared_total,
        'per_boundary_shared_windows': per_boundary_shared,
        'per_stream_window_counts': per_stream_win_counts,
    }
    return slice_id, masks, stream_summary, win_meta


def _export_to_dir(module: torch.nn.Module, in_dim: int, name: str, art_dir: Path) -> tuple:
    fp32_path = art_dir / 'models' / 'fp32' / f'{name}.onnx'
    q8_path = art_dir / 'models' / 'int8_ptq_mixed' / f'{name}.onnx'
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((4, in_dim), dtype=torch.float32)
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            dummy,
            str(fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
        )
    onnx.checker.check_model(onnx.load(str(fp32_path)))
    q8_bytes = convert_model_to_q8_0(fp32_path, q8_path, block_size=16)
    return fp32_path, fp32_path.stat().st_size, q8_path, int(q8_bytes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--force-recollect', action='store_true')
    ap.add_argument('--install-runtime', action='store_true',
                    help='Copy exported artifact/ into V8_1_edge_int8/runtime/artifacts/eefp_strict_pure_ai/ and V8_1Exp/runtime/artifacts/eefp_strict_pure_ai/')
    ap.add_argument('--hidden-dim', type=int, default=32)
    ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--epsilon', type=float, default=0.01)
    ap.add_argument('--delta', type=float, default=0.05)
    ap.add_argument('--eta', type=float, default=0.10)
    ap.add_argument('--seed', type=int, default=20261227)
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / 'dev_unlabeled_3exit_strict_pure_ai.npz'
    data, collect_diag = collect_strict_pure_ai_dev_cache(
        DEFAULT_DEV_STREAMS, cache_path, force_recollect=args.force_recollect
    )

    X = data['X'].astype(np.float32)
    X2 = data['X2'].astype(np.float32)
    X_hist = np.concatenate([X, X2], axis=1).astype(np.float32)
    y1 = data['y1'].astype(bool)
    y2 = data['y2'].astype(bool)
    y3 = data['y3'].astype(bool)
    s1 = data['score1'].astype(np.float64)
    s2 = data['score2'].astype(np.float64)
    ex3_res = data['exit3_rescuable'].astype(bool)
    own_risk = data['own_risk'].astype(bool)
    def_atk = data['definite_attack'].astype(bool)
    def_norm = data['definite_normal'].astype(bool)
    core_ok = data['core_allowed'].astype(bool)
    media_el = data['media_eligible'].astype(bool)
    normal_ok = data['normal_ok'].astype(bool)
    is_benign_cal = data['is_benign_cal'].astype(bool)
    win_in_stream = data['win_in_stream']

    # Hard Strict Pure-AI cache purity assertions
    if len(X) != 140000:
        raise RuntimeError(f'Expected 140,000 dev rows, got {len(X)}')
    def_atk_sum = int(def_atk.sum())
    if def_atk_sum != 0:
        raise RuntimeError(f'Cache purity violation: definite_attack.sum() == {def_atk_sum} != 0')
    rule_col_max = {}
    for col in RULE_FEATURE_COLS:
        ci = FEATURE_NAMES.index(col)
        mabs = float(np.abs(X[:, ci]).max())
        rule_col_max[col] = mabs
        if mabs != 0.0:
            raise RuntimeError(f'Cache purity violation: feature {col} max_abs == {mabs} != 0.0')
    if collect_diag is not None:
        if collect_diag['forbidden_attack_rule_rows'] != 0:
            raise RuntimeError(f'Forbidden attack-rule rows in cache collection: {collect_diag["forbidden_attack_rule_rows"]}')
        if collect_diag['forbidden_benign_helper_rows'] != 0:
            raise RuntimeError(f'Forbidden benign-helper rows in cache collection: {collect_diag["forbidden_benign_helper_rows"]}')
        if collect_diag['windows_strict_pure_ai_true'] != collect_diag['windows_total']:
            raise RuntimeError('Not all collection windows had strict_pure_ai=True')

    # Strictly whole-window disjoint 6-split partitioning
    _, masks, stream_summary, win_meta = _build_6_slices(win_in_stream, is_benign_cal)
    tr, es_val, s2_all, ltt1_m, ltt2_m, hold_m = masks
    conf_cal = s2_all & is_benign_cal
    unused_s2_nonben = s2_all & (~is_benign_cal)
    hold_ben = hold_m & is_benign_cal

    op_masks = {
        'mlp_train': tr,
        'early_stop_val': es_val,
        'conformal_cal': conf_cal,
        'ltt_exit1_cal': ltt1_m,
        'ltt_exit2_cal': ltt2_m,
        'dev_audit_holdout': hold_m,
    }
    op_names = list(op_masks.keys())
    pairwise_overlap = {}
    for i in range(len(op_names)):
        for j in range(i + 1, len(op_names)):
            a, b = op_names[i], op_names[j]
            ov = int(np.sum(op_masks[a] & op_masks[b]))
            pairwise_overlap[f'{a}&{b}'] = ov
            if ov != 0:
                raise RuntimeError(f'Non-zero operational overlap {a}&{b}={ov}')

    # 1. Split-conformal calibration strictly on slice 2 (benign_cal nominal domain)
    nom_cal_1 = conf_cal & (~def_atk) & (~y1)
    nom_cal_2 = conf_cal & (~def_atk) & (~y2)
    s_cal_1 = np.sort(s1[nom_cal_1]).astype(np.float64)
    s_cal_2 = np.sort(s2[nom_cal_2]).astype(np.float64)
    pval_1_all = conformal_pvalues(s1, s_cal_1)
    pval_2_all = conformal_pvalues(s2, s_cal_2)

    # 2. Consistency MLP training (slice 0) with independent early stopping (slice 1 ONLY)
    t1_cons = (y1 == y3).astype(np.float32)
    t2_cons = (y2 == y3).astype(np.float32)

    center_1 = X[tr].mean(axis=0).astype(np.float32)
    scale_1 = np.maximum(X[tr].std(axis=0), 1e-3).astype(np.float32)
    X1_tr = np.clip((X[tr] - center_1) / scale_1, -20.0, 20.0)
    X1_es = np.clip((X[es_val] - center_1) / scale_1, -20.0, 20.0)
    X1_l1 = np.clip((X[ltt1_m] - center_1) / scale_1, -20.0, 20.0)
    X1_l2 = np.clip((X[ltt2_m] - center_1) / scale_1, -20.0, 20.0)
    X1_ho = np.clip((X[hold_m] - center_1) / scale_1, -20.0, 20.0)

    center_2 = X_hist[tr].mean(axis=0).astype(np.float32)
    scale_2 = np.maximum(X_hist[tr].std(axis=0), 1e-3).astype(np.float32)
    X2_tr = np.clip((X_hist[tr] - center_2) / scale_2, -20.0, 20.0)
    X2_es = np.clip((X_hist[es_val] - center_2) / scale_2, -20.0, 20.0)
    X2_l2 = np.clip((X_hist[ltt2_m] - center_2) / scale_2, -20.0, 20.0)
    X2_ho = np.clip((X_hist[hold_m] - center_2) / scale_2, -20.0, 20.0)

    t0 = time.perf_counter()
    mlp_1, loss_1 = train_consistency_mlp(
        X1_tr, t1_cons[tr], X1_es, t1_cons[es_val],
        hidden_dim=args.hidden_dim, depth=2, lr=1e-3, epochs=60, seed=args.seed,
    )
    mlp_2, loss_2 = train_consistency_mlp(
        X2_tr, t2_cons[tr], X2_es, t2_cons[es_val],
        hidden_dim=args.hidden_dim, depth=2, lr=1e-3, epochs=60, seed=args.seed + 1,
    )
    train_s = round(time.perf_counter() - t0, 2)

    with torch.inference_mode():
        p1_l1 = _sigmoid(mlp_1(torch.from_numpy(X1_l1)).numpy())
        p1_l2 = _sigmoid(mlp_1(torch.from_numpy(X1_l2)).numpy())
        p1_ho = _sigmoid(mlp_1(torch.from_numpy(X1_ho)).numpy())
        p2_l2 = _sigmoid(mlp_2(torch.from_numpy(X2_l2)).numpy())
        p2_ho = _sigmoid(mlp_2(torch.from_numpy(X2_ho)).numpy())

    def _exit1_allow(m):
        pv = pval_1_all[m]
        allow_n = (~y1[m]) & (~def_atk[m]) & ((pv > args.alpha) | def_norm[m])
        at_resc = (core_ok[m] | media_el[m]) & (~def_atk[m])
        allow_a = y1[m] & (~at_resc) & ((pv <= args.alpha) | def_atk[m])
        return allow_n, allow_a

    def _exit2_allow(m, sub=None):
        pv = pval_2_all[m] if sub is None else pval_2_all[m][sub]
        ym = y2[m] if sub is None else y2[m][sub]
        da = def_atk[m] if sub is None else def_atk[m][sub]
        ow = own_risk[m] if sub is None else own_risk[m][sub]
        no = normal_ok[m] if sub is None else normal_ok[m][sub]
        er = ex3_res[m] if sub is None else ex3_res[m][sub]
        allow_n = (~ym) & (~da) & (~ow) & ((pv > args.alpha) | no)
        allow_a = ym & (~er) & ((pv <= args.alpha) | da)
        return allow_n, allow_a

    delta_per_exit = float(args.delta) / 2.0
    u1_l1 = consistency_to_uncertainty_score(y1[ltt1_m], p1_l1)
    an1_l1, aa1_l1 = _exit1_allow(ltt1_m)
    ltt_1 = ltt_calibrate_two_thresholds(u1_l1, y3[ltt1_m], an1_l1, aa1_l1, EPSILONS, delta=delta_per_exit)

    def_ltt1 = ltt_1[f'{args.epsilon:.4g}']
    u1_l2 = consistency_to_uncertainty_score(y1[ltt2_m], p1_l2)
    an1_l2, aa1_l2 = _exit1_allow(ltt2_m)
    ex1_on_l2 = (an1_l2 & (u1_l2 <= def_ltt1['tau_low'])) | (aa1_l2 & (u1_l2 >= def_ltt1['tau_high']))
    unres_l2 = ~ex1_on_l2
    u2_l2 = consistency_to_uncertainty_score(y2[ltt2_m], p2_l2)
    an2_l2, aa2_l2 = _exit2_allow(ltt2_m, unres_l2)
    ltt_2 = ltt_calibrate_two_thresholds(
        u2_l2[unres_l2], y3[ltt2_m][unres_l2], an2_l2, aa2_l2, EPSILONS, delta=delta_per_exit
    )

    # 3-metric mathematically distinct Conformal audit on untouched slice 5 (hold_ben)
    ben_neg_1 = hold_ben & (~def_atk) & (~y1)
    ben_neg_2 = hold_ben & (~def_atk) & (~y2)
    ben_pos_2 = hold_ben & (~def_atk) & y2
    bpv1_neg = conformal_pvalues(s1[ben_neg_1], s_cal_1)
    bpv2_neg = conformal_pvalues(s2[ben_neg_2], s_cal_2)
    bpv1_all = conformal_pvalues(s1[hold_ben], s_cal_1)
    bpv2_all = conformal_pvalues(s2[hold_ben], s_cal_2)
    bpv2_pos = conformal_pvalues(s2[ben_pos_2], s_cal_2)
    alpha_audit = [
        {
            'alpha': float(alp),
            'n_holdout_benign_all': int(hold_ben.sum()),
            'n_benign_neg_pred_exit1': int(ben_neg_1.sum()),
            'n_benign_neg_pred_exit2': int(ben_neg_2.sum()),
            'exit1_neg_pred_pval_le_alpha_count': int((bpv1_neg <= alp).sum()) if ben_neg_1.any() else 0,
            'exit1_neg_pred_pval_le_alpha_rate': float((bpv1_neg <= alp).mean()) if ben_neg_1.any() else 0.0,
            'exit2_neg_pred_pval_le_alpha_count': int((bpv2_neg <= alp).sum()) if ben_neg_2.any() else 0,
            'exit2_neg_pred_pval_le_alpha_rate': float((bpv2_neg <= alp).mean()) if ben_neg_2.any() else 0.0,
            'exit1_all_benign_pval_le_alpha_rate': float((bpv1_all <= alp).mean()) if hold_ben.any() else 0.0,
            'exit2_all_benign_pval_le_alpha_rate': float((bpv2_all <= alp).mean()) if hold_ben.any() else 0.0,
            'exit2_benign_pos_pred_count': int(ben_pos_2.sum()),
            'exit2_benign_pos_pass_pval_count': int((bpv2_pos <= alp).sum()) if ben_pos_2.any() else 0,
        }
        for alp in ALPHA_GRID
    ]

    n_hold = int(hold_m.sum())
    u1_ho = consistency_to_uncertainty_score(y1[hold_m], p1_ho)
    u2_ho = consistency_to_uncertainty_score(y2[hold_m], p2_ho)
    an1_ho, aa1_ho = _exit1_allow(hold_m)
    an2_ho_all, aa2_ho_all = _exit2_allow(hold_m)
    y3_ho = y3[hold_m]

    holdout_ltt_audit = {}
    for eps in EPSILONS:
        ek = f'{eps:.4g}'
        e1 = ltt_1[ek]
        e2 = ltt_2[ek]
        ex1_n = an1_ho & (u1_ho <= e1['tau_low'])
        ex1_a = aa1_ho & (u1_ho >= e1['tau_high'])
        ex1 = ex1_n | ex1_a
        dis1 = int((ex1_n & y3_ho).sum() + (ex1_a & (~y3_ho)).sum())
        cnt1 = int(ex1.sum())

        rem = ~ex1
        ex2_n = rem & an2_ho_all & (u2_ho <= e2['tau_low'])
        ex2_a = rem & aa2_ho_all & (u2_ho >= e2['tau_high'])
        ex2 = ex2_n | ex2_a
        dis2 = int((ex2_n & y3_ho).sum() + (ex2_a & (~y3_ho)).sum())
        cnt2 = int(ex2.sum())

        cnt_tot = cnt1 + cnt2
        dis_tot = dis1 + dis2
        holdout_ltt_audit[ek] = {
            'epsilon': float(eps),
            'n_holdout': n_hold,
            'exit1': {
                'tau_low': float(e1['tau_low']),
                'tau_high': float(e1['tau_high']),
                'valid': bool(e1['valid']),
                'ee_count': cnt1,
                'ee_rate': cnt1 / float(n_hold),
                'disagree_count': dis1,
                'r_joint': dis1 / float(n_hold),
                'r_conditional': dis1 / float(max(1, cnt1)),
            },
            'exit2': {
                'tau_low': float(e2['tau_low']),
                'tau_high': float(e2['tau_high']),
                'valid': bool(e2['valid']),
                'ee_count': cnt2,
                'ee_rate': cnt2 / float(n_hold),
                'disagree_count': dis2,
                'r_joint': dis2 / float(n_hold),
                'r_conditional': dis2 / float(max(1, cnt2)),
            },
            'cascade_total': {
                'ee_count': cnt_tot,
                'ee_rate': cnt_tot / float(n_hold),
                'disagree_count': dis_tot,
                'r_joint': dis_tot / float(n_hold),
                'r_conditional': dis_tot / float(max(1, cnt_tot)),
                'within_2eps_union': bool((dis_tot / float(n_hold)) <= 2.0 * eps),
                'within_eps': bool((dis_tot / float(n_hold)) <= eps),
            },
        }

    # Simulated actual benign FPR at default epsilon (exit-level conditional FPR on hold_ben)
    def_ek = f'{args.epsilon:.4g}'
    e1_def, e2_def = ltt_1[def_ek], ltt_2[def_ek]
    hb_rel = is_benign_cal[hold_m]
    ex1_n_d = an1_ho & (u1_ho <= e1_def['tau_low'])
    ex1_a_d = aa1_ho & (u1_ho >= e1_def['tau_high'])
    ex1_d = ex1_n_d | ex1_a_d
    rem_d = ~ex1_d
    ex2_n_d = rem_d & an2_ho_all & (u2_ho <= e2_def['tau_low'])
    ex2_a_d = rem_d & aa2_ho_all & (u2_ho >= e2_def['tau_high'])
    ex2_d = ex2_n_d | ex2_a_d
    hb_ex1_tot = int((ex1_d & hb_rel).sum())
    hb_ex1_fp = int((ex1_a_d & hb_rel).sum())
    hb_ex2_tot = int((ex2_d & hb_rel).sum())
    hb_ex2_fp = int((ex2_a_d & hb_rel).sum())
    simulated_exit_benign_fpr = {
        'alpha': float(args.alpha),
        'epsilon': float(args.epsilon),
        'exit1_benign_exited': hb_ex1_tot,
        'exit1_benign_fp': hb_ex1_fp,
        'exit1_benign_fpr': float(hb_ex1_fp / hb_ex1_tot) if hb_ex1_tot else 0.0,
        'exit2_benign_exited': hb_ex2_tot,
        'exit2_benign_fp': hb_ex2_fp,
        'exit2_benign_fpr': float(hb_ex2_fp / hb_ex2_tot) if hb_ex2_tot else 0.0,
    }

    art_dir = out_dir / 'artifact'
    if art_dir.exists():
        shutil.rmtree(art_dir)
    fp32_1, fp32_1_b, q8_1, q8_1_b = _export_to_dir(mlp_1, X.shape[1], 'eefp_exit1_conformal', art_dir)
    fp32_2, fp32_2_b, q8_2, q8_2_b = _export_to_dir(mlp_2, X_hist.shape[1], 'eefp_exit2_conformal', art_dir)

    artifact = dict(
        version=ARTIFACT_VERSION,
        attack_labels_used=False,
        strict_pure_ai_trained=True,
        six_split_disjoint=True,
        window_disjoint=True,
        shared_windows_total=int(win_meta['shared_windows_total']),
        definite_attack_rows_in_cache=def_atk_sum,
        rule_feature_cols_max_abs=rule_col_max,
        window_config='512/10s+at_v2',
        routing_provenance_disclosure=(
            'preserve_unverified_source_alerts=True during dev trace collection: '
            'source_union = ~session_evidence & base["source_attack"] preserves frozen-source '
            'GAN-VAE alerts on unverified sessions without creating rule-only attacks.'
        ),
        target_definition='consistency_with_full_exit3_strict_pure_ai_y1==y3_y2==y3',
        default_alpha=float(args.alpha),
        default_epsilon=float(args.epsilon),
        delta=float(args.delta),
        delta_per_exit=delta_per_exit,
        reserved_eta=float(args.eta),
        in_dim=int(X.shape[1]),
        hidden_dim=int(args.hidden_dim),
        depth=2,
        feature_names=FEATURE_NAMES,
        feature_center=center_1,
        feature_scale=scale_1,
        conformal_s_cal_exit1=s_cal_1,
        ltt_table_exit1=ltt_1,
        exit2=dict(
            in_dim=int(X_hist.shape[1]),
            hidden_dim=int(args.hidden_dim),
            depth=2,
            use_history=True,
            feature_names=FEATURE_NAMES + EXIT2_FEATURE_NAMES,
            feature_center=center_2,
            feature_scale=scale_2,
            conformal_s_cal_exit2=s_cal_2,
            ltt_table_exit2=ltt_2,
        ),
        reserved_window_1000=statistical_reserved_count(1000, args.eta, args.delta),
        reserved_window_512=statistical_reserved_count(512, args.eta, args.delta),
        reserved_window_256=statistical_reserved_count(256, args.eta, args.delta),
        slice_bounds=list(SLICE_BOUNDS),
        slice_names=list(SLICE_NAMES),
    )
    pkl_path = art_dir / 'eefp_conformal_strict_pure_ai.pkl'
    save_portable(artifact, pkl_path)

    exported_files = {
        'eefp_conformal_strict_pure_ai.pkl': {'bytes': int(pkl_path.stat().st_size), 'sha256': sha256_file(pkl_path)},
        'models/fp32/eefp_exit1_conformal.onnx': {'bytes': int(fp32_1_b), 'sha256': sha256_file(fp32_1)},
        'models/int8_ptq_mixed/eefp_exit1_conformal.onnx': {'bytes': int(q8_1_b), 'sha256': sha256_file(q8_1)},
        'models/fp32/eefp_exit2_conformal.onnx': {'bytes': int(fp32_2_b), 'sha256': sha256_file(fp32_2)},
        'models/int8_ptq_mixed/eefp_exit2_conformal.onnx': {'bytes': int(q8_2_b), 'sha256': sha256_file(q8_2)},
    }
    created_at_utc = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    manifest = {
        'schema': 'eefp_bundle_manifest_v1',
        'version': ARTIFACT_VERSION,
        'strict_pure_ai_trained': True,
        'attack_labels_used': False,
        'source_report': 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json',
        'created_at_utc': created_at_utc,
        'precisions': ['fp32', 'int8_ptq_mixed'],
        'files': exported_files,
    }
    (art_dir / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')

    installed_paths = []
    if args.install_runtime:
        for dst in (
            EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai',
            DATN_ROOT / 'V8_1Exp' / 'runtime' / 'artifacts' / 'eefp_strict_pure_ai',
        ):
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(art_dir, dst)
            installed_paths.append(str(dst))
        print(f'[STRICT-EEFP] Installed clean artifact to {installed_paths}', flush=True)

    rep = {
        'schema': 'eefp_strict_pure_ai_clean6_v1',
        'created_at_utc': created_at_utc,
        'version': ARTIFACT_VERSION,
        'attack_labels_used': False,
        'strict_pure_ai_trained': True,
        'six_split_disjoint': True,
        'window_disjoint': True,
        'shared_windows_total': int(win_meta['shared_windows_total']),
        'per_boundary_shared_windows': win_meta['per_boundary_shared_windows'],
        'per_stream_window_counts': win_meta['per_stream_window_counts'],
        'routing_provenance_disclosure': artifact['routing_provenance_disclosure'],
        'window_config': '512/10s+at_v2',
        'seed': int(args.seed),
        'train_seconds': train_s,
        'cache_path': str(cache_path),
        'cache_sha256': sha256_file(cache_path),
        'cache_purity': {
            'total_dev_rows': int(len(X)),
            'definite_attack_rows_in_cache': def_atk_sum,
            'definite_normal_rows_in_cache': int(def_norm.sum()),
            'rule_feature_cols_max_abs': rule_col_max,
            'y1_attack_rate': float(y1.mean()),
            'y2_attack_rate': float(y2.mean()),
            'y3_attack_rate': float(y3.mean()),
        },
        'collection_diagnostics': collect_diag,
        'delta_total': float(args.delta),
        'delta_per_exit_union_bound': delta_per_exit,
        'slice_bounds': list(SLICE_BOUNDS),
        'slice_names': list(SLICE_NAMES),
        'stream_summary': stream_summary,
        'pairwise_overlap': pairwise_overlap,
        'counts': {
            'total_dev_rows': int(len(X)),
            'mlp_train_rows': int(tr.sum()),
            'early_stop_val_rows': int(es_val.sum()),
            'conformal_cal_slice_total_rows': int(s2_all.sum()),
            'conformal_cal_benign_raw_rows': int(conf_cal.sum()),
            'conformal_cal_unused_non_benign_rows': int(unused_s2_nonben.sum()),
            'benign_conformal_cal_rows_exit1': int(nom_cal_1.sum()),
            'benign_conformal_cal_rows_exit2': int(nom_cal_2.sum()),
            'ltt_exit1_cal_rows': int(ltt1_m.sum()),
            'ltt_exit2_cal_rows': int(ltt2_m.sum()),
            'ltt_exit2_unresolved_rows': int(unres_l2.sum()),
            'dev_audit_holdout_rows': n_hold,
            'dev_audit_holdout_benign_rows': int(hold_ben.sum()),
        },
        'consistency_rates': {
            'train_exit1_agree': float(t1_cons[tr].mean()),
            'early_stop_exit1_agree': float(t1_cons[es_val].mean()),
            'early_stop_exit1_bce': float(loss_1),
            'train_exit2_agree': float(t2_cons[tr].mean()),
            'early_stop_exit2_agree': float(t2_cons[es_val].mean()),
            'early_stop_exit2_bce': float(loss_2),
            'holdout_exit1_agree': float(t1_cons[hold_m].mean()),
            'holdout_exit2_agree': float(t2_cons[hold_m].mean()),
        },
        'split_conformal_holdout_audit': alpha_audit,
        'simulated_exit_benign_fpr': simulated_exit_benign_fpr,
        'ltt_exit1_table': ltt_1,
        'ltt_exit2_table': ltt_2,
        'holdout_ltt_audit': holdout_ltt_audit,
        'exported_files': exported_files,
        'installed_runtime_dirs': installed_paths,
    }
    json_path = out_dir / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.json'
    md_path = out_dir / 'EEFP_STRICT_PURE_AI_CLEAN6_REPORT.md'
    json_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')

    h01 = holdout_ltt_audit['0.01']
    a01 = next(x for x in alpha_audit if abs(x['alpha'] - 0.01) < 1e-12)
    md = [
        f'# Huấn luyện lại EEFP `Strict Pure-AI + Clean-6Split Whole-Window Disjoint` (`{ARTIFACT_VERSION}`)',
        '',
        f"- **Thời điểm (UTC):** `{rep['created_at_utc']}` | **Seed:** `{rep['seed']}` | **Train:** `{train_s}s`",
        f"- **Cache mới:** `{rep['cache_purity']['total_dev_rows']:,}` dòng (`SHA-256={rep['cache_sha256'][:16]}...`), **`definite_attack={def_atk_sum}`**, **`max|unsupported/behavior_bad/protocol_error|=0.0`**",
        f"- **Disjointness 6-split (nguyên cửa sổ):** `15/15` cặp row overlap = `0`, **`shared_windows_total={win_meta['shared_windows_total']}`**, `delta_1=delta_2={delta_per_exit}`",
        f"- **Công khai nguồn gốc routing:** `preserve_unverified_source_alerts=True` (chỉ bảo toàn cảnh báo GAN-VAE nguồn đóng băng trên phiên chưa xác thực, `0` luật ép nhãn Attack).",
        '',
        f"## 1. Kiểm toán LTT trên tập `dev_audit_holdout` ({n_hold:,} gói, `eps=0.01`, `alpha=0.01`)",
        '',
        '| Exit | `tau_low` | `tau_high` | Valid | EE Rate | Disagreements | `r_joint` | `r_conditional` |',
        '|---|---:|---:|:---:|---:|---:|---:|---:|',
        f"| Exit 1 | `{h01['exit1']['tau_low']}` | `{h01['exit1']['tau_high']}` | {'YES' if h01['exit1']['valid'] else 'NO'} | {h01['exit1']['ee_rate']*100:.2f}% | {h01['exit1']['disagree_count']} | {h01['exit1']['r_joint']*100:.3f}% | {h01['exit1']['r_conditional']*100:.3f}% |",
        f"| Exit 2 | `{h01['exit2']['tau_low']}` | `{h01['exit2']['tau_high']}` | {'YES' if h01['exit2']['valid'] else 'NO'} | {h01['exit2']['ee_rate']*100:.2f}% | {h01['exit2']['disagree_count']} | {h01['exit2']['r_joint']*100:.3f}% | {h01['exit2']['r_conditional']*100:.3f}% |",
        f"| **Cascade** | — | — | — | **{h01['cascade_total']['ee_rate']*100:.2f}%** | **{h01['cascade_total']['disagree_count']}** | **{h01['cascade_total']['r_joint']*100:.3f}%** | **{h01['cascade_total']['r_conditional']*100:.3f}%** |",
        '',
        '## 2. Kiểm toán 3 chỉ số Conformal phân biệt trên `hold_ben` (`alpha=0.01`)',
        '',
        f"- **Tỷ lệ `p <= alpha` trong nhóm dự đoán âm (`~y`):** Exit-1 `{a01['exit1_neg_pred_pval_le_alpha_count']}/{a01['n_benign_neg_pred_exit1']}` = **`{a01['exit1_neg_pred_pval_le_alpha_rate']*100:.3f}%`**; Exit-2 `{a01['exit2_neg_pred_pval_le_alpha_count']}/{a01['n_benign_neg_pred_exit2']}` = **`{a01['exit2_neg_pred_pval_le_alpha_rate']*100:.3f}%`**",
        f"- **Tỷ lệ `p <= alpha` trên TOÀN BỘ `hold_ben` ({a01['n_holdout_benign_all']:,}):** Exit-1 **`{a01['exit1_all_benign_pval_le_alpha_rate']*100:.3f}%`**; Exit-2 **`{a01['exit2_all_benign_pval_le_alpha_rate']*100:.3f}%`** (ứng viên `y2=1` lành qua cổng p-value: `{a01['exit2_benign_pos_pass_pval_count']}/{a01['exit2_benign_pos_pred_count']}`)",
        f"- **FPR mô phỏng có điều kiện trên nhóm benign thoát tại từng Exit (`eps=0.01`):** Exit-1 `{hb_ex1_fp}/{hb_ex1_tot}` = **`{simulated_exit_benign_fpr['exit1_benign_fpr']*100:.3f}%`**; Exit-2 `{hb_ex2_fp}/{hb_ex2_tot}` = **`{simulated_exit_benign_fpr['exit2_benign_fpr']*100:.3f}%`**",
        '',
        '## 3. Artifact xuất bản (không ghi đè GAN-VAE nền & legacy EEFP)',
        '',
        '| File | Bytes | SHA-256 (16 ký tự đầu) |',
        '|---|---:|---|',
    ]
    for fn, meta in exported_files.items():
        md.append(f"| `{fn}` | {meta['bytes']:,} | `{meta['sha256'][:16]}...` |")
    md.append('')
    md_path.write_text('\n'.join(md), encoding='utf-8')
    print(f'[STRICT-EEFP DONE] Saved {json_path} and {md_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
