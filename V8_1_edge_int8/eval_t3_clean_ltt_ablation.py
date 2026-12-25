# -*- coding: utf-8 -*-
"""Step 2.1 — Strictly Disjoint 6-Split LTT Clean Ablation (Zero runtime/ edits).

Directly addresses the two core statistical critiques of T3 Conformal/LTT:
  1. Original `train_conformal_eefp.py` reused `ltt_val` (80..100%) for BOTH MLP
     early stopping and LTT threshold calibration.
  2. Original `train_conformal_eefp.py` calibrated Exit 2 on the unresolved subset
     `~ex1_default` of the exact same `ltt_val` slice used to pick Exit 1 thresholds.

This script builds 6 strictly pairwise-disjoint chronological slices per dev stream
on `dev_unlabeled_3exit.npz` (140,000 rows, 0% attack labels in target/loss):
  - Slice 0 (00%..45%, 63,000 rows): `mlp_train`
  - Slice 1 (45%..58%, 18,200 rows): `early_stop_val` (early stopping ONLY)
  - Slice 2 (58%..70%, 16,800 rows; 9,600 benign_cal): `conformal_cal` (s_cal ONLY)
  - Slice 3 (70%..82%, 16,800 rows): `ltt_exit1_cal` (delta_1 = delta / 2)
  - Slice 4 (82%..92%, 14,000 rows): `ltt_exit2_cal` (frozen Exit 1 -> unresolved, delta_2 = delta / 2)
  - Slice 5 (92%..100%, 11,200 rows): `dev_audit_holdout` (untouched audit slice)

Exports clean FP32 & Q8_0 (W8A32) ONNX heads and `eefp_conformal_clean.pkl` strictly
into `--out`, runs a mandatory 0-diff harness parity check on `exp_1_3` vs
`EXP_1_3_REPORT.json`, and evaluates Original `T3` vs `T3-Clean-6Split` side-by-side
on `exp_1_3`, `exp_1_2b`, `t4_blind_8h`, and all 4 `4DS` datasets (`ort_threads=1`).
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import concurrent.futures
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN_ROOT / 'T2_mqtt_testbed'
for _p in (EDGE_ROOT, T2_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_t2_locked import verify_lock
from quantize_q8_0 import convert_model_to_q8_0
from runtime.controller import build_engine
from runtime.core.onnx_backend import OnnxRunner
from runtime.early_exit.conformal_eefp import (
    ConformalEEFPPredictor,
    conformal_pvalues,
    consistency_to_uncertainty_score,
    ltt_calibrate_two_thresholds,
    statistical_reserved_count,
)
from runtime.early_exit.eefp_predictor import EXIT2_FEATURE_NAMES, FEATURE_NAMES, _sigmoid
from runtime.io.packet_io import open_capture
from runtime.io.portable_io import save_portable
from runtime.io.session_stream import SessionBuffer
from runtime.paths import RUNTIME_DIR
from t4_feature_extract import _resolve_locked_pcap, load_4ds_specs
from train_conformal_eefp import DEFAULT_DEV_STREAMS, sha256_file, train_consistency_mlp

DEFAULT_OUT = EDGE_ROOT / 'outputs' / 't3_clean_ltt_ablation'
DEFAULT_CACHE = EDGE_ROOT / 'outputs' / 'conformal_eefp' / 'dev_unlabeled_3exit.npz'
DEFAULT_EXP13_LOCK = T2_ROOT / 'exp_1_3_locked'
DEFAULT_EXP12_LOCK = T2_ROOT / 'exp_1_2b_interleaved_blind_locked'
EXP13_REF_JSON = EDGE_ROOT / 'outputs' / 'exp_1_3_eval' / 'EXP_1_3_REPORT.json'
EPSILONS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
ALPHA_GRID = [0.005, 0.01, 0.02, 0.05, 0.10]

# Exact chronological fractions summing to 1.00
SLICE_BOUNDS = (0.00, 0.45, 0.58, 0.70, 0.82, 0.92, 1.00)
SLICE_NAMES = (
    'mlp_train',
    'early_stop_val',
    'conformal_cal',
    'ltt_exit1_cal',
    'ltt_exit2_cal',
    'dev_audit_holdout',
)


def _default_t4_lock() -> Path:
    for cand in (
        EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked',
        EDGE_ROOT.parent / 'outputs' / 't4_blind_8h_data' / 'locked',
    ):
        if (cand / 'LOCK.json').is_file():
            return cand
    return EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked' / 'locked'


def _cm_dict(tp: int, fp: int, tn: int, fn: int) -> dict:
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
        'total': int(n),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'fpr': float(fpr),
        'balanced_accuracy': float(bal),
        'mcc': float(mcc),
    }


def _exit_bucket(scorer: str) -> int:
    s = scorer or ''
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 0
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 1
    return 2


def _export_to_dir(module: torch.nn.Module, in_dim: int, name: str, out_dir: Path) -> tuple:
    fp32_path = out_dir / 'models' / 'fp32' / f'{name}.onnx'
    q8_path = out_dir / 'models' / 'int8_ptq_mixed' / f'{name}.onnx'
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


def _build_6_slices(win_in_stream: np.ndarray, is_benign_cal: np.ndarray) -> tuple:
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
    for st, ln in zip(starts, lens):
        cuts = [int(round(ln * f)) for f in SLICE_BOUNDS]
        cuts[0] = 0
        cuts[-1] = ln
        for sid in range(6):
            slice_id[st + cuts[sid]: st + cuts[sid + 1]] = sid

    if np.any(slice_id >= 6):
        raise RuntimeError('Unassigned rows found in 6-split partitioning')

    masks = [slice_id == sid for sid in range(6)]
    for i in range(6):
        for j in range(i + 1, 6):
            ov = int(np.sum(masks[i] & masks[j]))
            if ov != 0:
                raise RuntimeError(f'Slice overlap detected between {i} and {j}: {ov}')
    if int(sum(int(m.sum()) for m in masks)) != len(win_in_stream):
        raise RuntimeError('6-split union does not equal total rows')

    stream_summary = [
        {'name': DEFAULT_DEV_STREAMS[k][4], 'role': DEFAULT_DEV_STREAMS[k][1], 'start': starts[k], 'length': lens[k]}
        for k in range(len(starts))
    ]
    return slice_id, masks, stream_summary


def train_clean_6split(cache_path: Path, out_dir: Path, hidden_dim: int = 32, alpha: float = 0.01,
                       epsilon: float = 0.01, delta: float = 0.05, eta: float = 0.10,
                       seed: int = 20261217) -> dict:
    data = dict(np.load(cache_path, allow_pickle=False))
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

    slice_id, masks, stream_summary = _build_6_slices(win_in_stream, is_benign_cal)
    tr, es_val, s2_all, ltt1_m, ltt2_m, hold_m = masks
    conf_cal = s2_all & is_benign_cal
    unused_s2_nonben = s2_all & (~is_benign_cal)
    hold_ben = hold_m & is_benign_cal

    # Verify strict disjointness of operational calibration masks
    op_masks = {'mlp_train': tr, 'early_stop_val': es_val, 'conformal_cal': conf_cal,
                'ltt_exit1_cal': ltt1_m, 'ltt_exit2_cal': ltt2_m, 'dev_audit_holdout': hold_m}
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

    # 2. Consistency MLP training (slice 0) with independent early-stopping (slice 1 ONLY)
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
        hidden_dim=hidden_dim, depth=2, lr=1e-3, epochs=60, seed=seed,
    )
    mlp_2, loss_2 = train_consistency_mlp(
        X2_tr, t2_cons[tr], X2_es, t2_cons[es_val],
        hidden_dim=hidden_dim, depth=2, lr=1e-3, epochs=60, seed=seed + 1,
    )
    train_s = round(time.perf_counter() - t0, 2)

    with torch.inference_mode():
        p1_l1 = _sigmoid(mlp_1(torch.from_numpy(X1_l1)).numpy())
        p1_l2 = _sigmoid(mlp_1(torch.from_numpy(X1_l2)).numpy())
        p1_ho = _sigmoid(mlp_1(torch.from_numpy(X1_ho)).numpy())
        p2_l2 = _sigmoid(mlp_2(torch.from_numpy(X2_l2)).numpy())
        p2_ho = _sigmoid(mlp_2(torch.from_numpy(X2_ho)).numpy())

    # Helper to compute Exit 1 / Exit 2 gating masks
    def _exit1_allow(m):
        pv = pval_1_all[m]
        allow_n = (~y1[m]) & (~def_atk[m]) & ((pv > alpha) | def_norm[m])
        at_resc = (core_ok[m] | media_el[m]) & (~def_atk[m])
        allow_a = y1[m] & (~at_resc) & ((pv <= alpha) | def_atk[m])
        return allow_n, allow_a

    def _exit2_allow(m, sub=None):
        pv = pval_2_all[m] if sub is None else pval_2_all[m][sub]
        ym = y2[m] if sub is None else y2[m][sub]
        da = def_atk[m] if sub is None else def_atk[m][sub]
        ow = own_risk[m] if sub is None else own_risk[m][sub]
        no = normal_ok[m] if sub is None else normal_ok[m][sub]
        er = ex3_res[m] if sub is None else ex3_res[m][sub]
        allow_n = (~ym) & (~da) & (~ow) & ((pv > alpha) | no)
        allow_a = ym & (~er) & ((pv <= alpha) | da)
        return allow_n, allow_a

    # 3. LTT Exit 1 strictly on slice 3 with delta_1 = delta / 2.0 (union bound across 2 exits)
    delta_per_exit = float(delta) / 2.0
    u1_l1 = consistency_to_uncertainty_score(y1[ltt1_m], p1_l1)
    an1_l1, aa1_l1 = _exit1_allow(ltt1_m)
    ltt_1 = ltt_calibrate_two_thresholds(u1_l1, y3[ltt1_m], an1_l1, aa1_l1, EPSILONS, delta=delta_per_exit)

    # 4. Freeze Exit 1 thresholds from slice 3 -> apply to slice 4 -> calibrate Exit 2 strictly on slice 4
    def_ltt1 = ltt_1[f'{epsilon:.4g}']
    u1_l2 = consistency_to_uncertainty_score(y1[ltt2_m], p1_l2)
    an1_l2, aa1_l2 = _exit1_allow(ltt2_m)
    ex1_on_l2 = (an1_l2 & (u1_l2 <= def_ltt1['tau_low'])) | (aa1_l2 & (u1_l2 >= def_ltt1['tau_high']))
    unres_l2 = ~ex1_on_l2
    u2_l2 = consistency_to_uncertainty_score(y2[ltt2_m], p2_l2)
    an2_l2, aa2_l2 = _exit2_allow(ltt2_m, unres_l2)
    ltt_2 = ltt_calibrate_two_thresholds(
        u2_l2[unres_l2], y3[ltt2_m][unres_l2], an2_l2, aa2_l2, EPSILONS, delta=delta_per_exit
    )

    # 5. Untouched audit on slice 5 (`dev_audit_holdout`)
    ben_nom_1 = hold_ben & (~def_atk) & (~y1)
    ben_nom_2 = hold_ben & (~def_atk) & (~y2)
    bpv1 = conformal_pvalues(s1[ben_nom_1], s_cal_1)
    bpv2 = conformal_pvalues(s2[ben_nom_2], s_cal_2)
    alpha_audit = [
        {
            'alpha': float(alp),
            'n_benign_holdout_exit1': int(ben_nom_1.sum()),
            'n_benign_holdout_exit2': int(ben_nom_2.sum()),
            'exit1_nominal_fpr': float((bpv1 <= alp).mean()) if ben_nom_1.any() else 0.0,
            'exit2_nominal_fpr': float((bpv2 <= alp).mean()) if ben_nom_2.any() else 0.0,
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

    # 6. Export clean ONNX heads & pickle STRICTLY inside out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _, fp32_1_b, _, q8_1_b = _export_to_dir(mlp_1, X.shape[1], 'eefp_exit1_conformal', out_dir)
    _, fp32_2_b, _, q8_2_b = _export_to_dir(mlp_2, X_hist.shape[1], 'eefp_exit2_conformal', out_dir)

    artifact = dict(
        version='T3-Clean-6Split-LTT-20261225',
        attack_labels_used=False,
        target_definition='consistency_with_full_exit3_y1==y3_y2==y3',
        default_alpha=float(alpha),
        default_epsilon=float(epsilon),
        delta=float(delta),
        delta_per_exit=delta_per_exit,
        reserved_eta=float(eta),
        in_dim=int(X.shape[1]),
        hidden_dim=int(hidden_dim),
        depth=2,
        feature_names=FEATURE_NAMES,
        feature_center=center_1,
        feature_scale=scale_1,
        conformal_s_cal_exit1=s_cal_1,
        ltt_table_exit1=ltt_1,
        exit2=dict(
            in_dim=int(X_hist.shape[1]),
            hidden_dim=int(hidden_dim),
            depth=2,
            use_history=True,
            feature_names=FEATURE_NAMES + EXIT2_FEATURE_NAMES,
            feature_center=center_2,
            feature_scale=scale_2,
            conformal_s_cal_exit2=s_cal_2,
            ltt_table_exit2=ltt_2,
        ),
        reserved_window_1000=statistical_reserved_count(1000, eta, delta),
        reserved_window_512=statistical_reserved_count(512, eta, delta),
        reserved_window_256=statistical_reserved_count(256, eta, delta),
        slice_bounds=list(SLICE_BOUNDS),
        slice_names=list(SLICE_NAMES),
    )
    clean_pkl = out_dir / 'eefp_conformal_clean.pkl'
    save_portable(artifact, clean_pkl)

    return {
        'version': artifact['version'],
        'attack_labels_used': False,
        'train_seconds': train_s,
        'seed': int(seed),
        'delta_total': float(delta),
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
        'ltt_exit1_table': ltt_1,
        'ltt_exit2_table': ltt_2,
        'holdout_ltt_audit': holdout_ltt_audit,
        'onnx_sizes_bytes': {
            'eefp_exit1_conformal_fp32': fp32_1_b,
            'eefp_exit1_conformal_q8_0': q8_1_b,
            'eefp_exit2_conformal_fp32': fp32_2_b,
            'eefp_exit2_conformal_q8_0': q8_2_b,
        },
        'artifact_path': str(clean_pkl),
        'artifact_sha256': sha256_file(clean_pkl),
    }


def _eval_one_task(task: dict) -> dict:
    """In-process exact `runtime/run.py` replica with optional clean head injection."""
    os.environ['V8_PRECISION'] = 'int8_ptq_mixed'
    os.environ['V8_ORT_THREADS'] = '1'
    seed = 20261102
    np.random.seed(seed)

    pcap_paths = [Path(x) for x in task['pcaps']]
    variant = task['variant']  # 'orig_t3' or 'clean_6split'
    max_packets = int(task['max_packets'])
    max_buffer_seconds = float(task['max_buffer_seconds'])
    at_v2 = bool(task['at_v2'])
    continuous_stream = True
    adaptive_behavior = True

    engine = build_engine(
        policy='bounded_routed',
        adaptation=True,
        session_mode='guard',
        reference_lifecycle=False,
        robust_reference=False,
        selective_union=False,
        seed=seed,
    )
    engine.eefp_enabled = True
    engine.eefp_exit2_enabled = True
    engine.conformal_eefp = True
    engine.conformal_alpha = None
    engine.conformal_epsilon = None
    engine.conformal_eta = 0.10
    engine.preserve_unverified_source_alerts = False
    engine.early_exit = True

    if variant == 'orig_t3':
        engine.eefp = ConformalEEFPPredictor(RUNTIME_DIR / 'artifacts' / 'eefp_conformal.pkl')
    elif variant == 'clean_6split':
        out_dir = Path(task['clean_out_dir'])
        pred = ConformalEEFPPredictor(out_dir / 'eefp_conformal_clean.pkl')
        pred.model = OnnxRunner('eefp_exit1_conformal', precision='int8_ptq_mixed', threads=1, base_dir=out_dir)
        pred.model_2 = OnnxRunner('eefp_exit2_conformal', precision='int8_ptq_mixed', threads=1, base_dir=out_dir)
        engine.eefp = pred
    else:
        raise ValueError(f'Unknown variant: {variant}')

    stream = SessionBuffer(
        engine,
        max_packets=max_packets,
        max_wait_seconds=max_buffer_seconds,
        session_mode='guard',
        early_session_alerts=False,
        early_probe_policy='interval',
        adaptive_flush_seconds=None,
        adaptive_behavior=adaptive_behavior,
        at_v2=at_v2,
    )

    preds = []
    exits = []
    v8_e1 = v8_e2 = v8_e3 = ref_updates = rollbacks = 0
    t0 = time.perf_counter()

    def _consume(event):
        nonlocal v8_e1, v8_e2, v8_e3, ref_updates, rollbacks
        if event is None:
            return
        r = event['result']
        op = r['attack']
        srecs = r['session_records']
        for j in range(len(op)):
            preds.append(1 if int(op[j]) == 1 else 0)
            exits.append(_exit_bucket(srecs[j]['scorer']))
        v8_e1 += int(r.get('v8_exit1_packets', 0))
        v8_e2 += int(r.get('v8_exit2_packets', 0))
        v8_e3 += int(r.get('v8_exit3_packets', 0))
        ref_updates += int(r.get('reference_refreshed', 0))
        rollbacks += int(r.get('rollback', 0))

    next_id = 0
    clock_base = 0.0
    for fi, path in enumerate(pcap_paths):
        first_ts = None
        local = 0
        with path.open('rb') as src:
            link, packets, _ = open_capture(src)
            for ts, packet in packets:
                if first_ts is None:
                    first_ts = float(ts)
                clock = max(stream.watermark, clock_base + max(0.0, float(ts) - first_ts))
                meta = dict(file_index=fi, local_packet_index=local, epoch_time=float(ts))
                for event in stream.push_packet(packet, link, next_id, clock, meta):
                    _consume(event)
                stream.drain_alerts()
                next_id += 1
                local += 1
            if (not continuous_stream) or (fi == len(pcap_paths) - 1):
                _consume(stream.finish_input())
            clock_base = stream.watermark + 1e-6

    wall = round(time.perf_counter() - t0, 2)
    y_pred = np.asarray(preds, dtype=np.uint8)
    ex_arr = np.asarray(exits, dtype=np.uint8)
    y_true = np.load(task['y_npy'])
    if len(y_pred) != len(y_true):
        raise RuntimeError(f"{task['dataset']}/{variant}: len mismatch {len(y_pred)} != {len(y_true)}")

    valid = (y_true == 0) | (y_true == 1)
    yt = y_true[valid]
    yp = y_pred[valid]
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    m = _cm_dict(tp, fp, tn, fn)
    n_tot = int(len(y_pred))
    b1 = int(np.sum(ex_arr == 0))
    b2 = int(np.sum(ex_arr == 1))
    b3 = int(np.sum(ex_arr == 2))
    return {
        'dataset': task['dataset'],
        'variant': variant,
        'profile': f"{'V8.5.3(512/10s)' if at_v2 else 'V8.5.2+T3(1000/30s)'}",
        'total_processed_packets': n_tot,
        'labeled_packets': int(valid.sum()),
        'unknown_packets': int(n_tot - int(valid.sum())),
        'metrics': m,
        'scorer_exits': {
            'exit1': b1, 'exit2': b2, 'exit3': b3,
            'exit1_pct': b1 / float(n_tot) * 100.0,
            'exit2_pct': b2 / float(n_tot) * 100.0,
            'exit3_pct': b3 / float(n_tot) * 100.0,
            'ee_pct': (b1 + b2) / float(n_tot) * 100.0,
        },
        'engine_exits': {
            'exit1': v8_e1, 'exit2': v8_e2, 'exit3': v8_e3,
            'ee_pct': (v8_e1 + v8_e2) / float(max(1, v8_e1 + v8_e2 + v8_e3)) * 100.0,
        },
        'reference_updates': ref_updates,
        'rollbacks': rollbacks,
        'wall_seconds': wall,
    }


def _write_md(rep: dict, md_path: Path):
    cal = rep['clean_6split_calibration']
    h1 = cal['holdout_ltt_audit']['0.01']
    lines = [
        '# T3-Clean-6Split LTT Ablation (Zero `runtime/` Edits)',
        '',
        f"- **Thời điểm:** `{rep['created_at_utc']}` | **Tổng thời gian:** `{rep['total_wall_seconds']:.1f}s`",
        f"- **6 phân vùng rời nhau (pairwise overlap = 0):** `{cal['slice_names']}` với biên `{cal['slice_bounds']}`",
        f"- **Union bound 2 exit:** `delta_total = {cal['delta_total']}`, `delta_per_exit = {cal['delta_per_exit_union_bound']}`",
        f"- **Harness parity trên `exp_1_3` (`orig_t3` vs `EXP_1_3_REPORT.json`):** `{rep['exp_1_3_harness_parity']['exact_match']}` (ΔTP={rep['exp_1_3_harness_parity']['delta_tp']}, ΔFP={rep['exp_1_3_harness_parity']['delta_fp']}, ΔTN={rep['exp_1_3_harness_parity']['delta_tn']}, ΔFN={rep['exp_1_3_harness_parity']['delta_fn']})",
        '',
        '## 1. Kiểm toán trên `dev_audit_holdout` (11,200 gói chưa từng chạm, `epsilon=0.01`)',
        '',
        f"- **Exit 1:** `tau=[{h1['exit1']['tau_low']}, {h1['exit1']['tau_high']}]`, valid=`{h1['exit1']['valid']}`, EE=`{h1['exit1']['ee_rate']*100:.2f}%`, `R_joint={h1['exit1']['r_joint']*100:.3f}%`, `R_cond={h1['exit1']['r_conditional']*100:.3f}%`",
        f"- **Exit 2:** `tau=[{h1['exit2']['tau_low']}, {h1['exit2']['tau_high']}]`, valid=`{h1['exit2']['valid']}`, EE=`{h1['exit2']['ee_rate']*100:.2f}%`, `R_joint={h1['exit2']['r_joint']*100:.3f}%`, `R_cond={h1['exit2']['r_conditional']*100:.3f}%`",
        f"- **Cascade:** EE=`{h1['cascade_total']['ee_rate']*100:.2f}%`, `R_joint={h1['cascade_total']['r_joint']*100:.3f}%`, `R_cond={h1['cascade_total']['r_conditional']*100:.3f}%`",
        '',
        '## 2. Đối chứng trực tiếp Original T3 vs T3-Clean-6Split (`Q8_0 W8A32`, `ort_threads=1`)',
        '',
        '| Dataset | Profile | Orig F1 | Clean F1 | Orig FPR | Clean FPR | ΔFP | ΔFN | Orig EE% | Clean EE% |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for c in rep['comparisons']:
        o = c['orig_t3']['metrics']
        n = c['clean_6split']['metrics']
        lines.append(
            f"| `{c['dataset']}` | `{c['orig_t3']['profile']}` | {o['f1']*100:.3f}% | {n['f1']*100:.3f}% "
            f"| {o['fpr']*100:.3f}% | {n['fpr']*100:.3f}% | {c['delta_fp']:+d} | {c['delta_fn']:+d} "
            f"| {c['orig_t3']['scorer_exits']['ee_pct']:.2f}% | {c['clean_6split']['scorer_exits']['ee_pct']:.2f}% |"
        )
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--t4-lock-dir', type=Path, default=_default_t4_lock())
    p.add_argument('--exp13-lock-dir', type=Path, default=DEFAULT_EXP13_LOCK)
    p.add_argument('--exp12-lock-dir', type=Path, default=DEFAULT_EXP12_LOCK)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261217)
    args = p.parse_args()

    t_start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp_y = args.out / '_tmp_labels'
    tmp_y.mkdir(parents=True, exist_ok=True)

    print('[T3-CLEAN] Stage 1: Training strictly disjoint 6-split Conformal/LTT heads...', flush=True)
    clean_cal = train_clean_6split(args.cache, args.out, seed=args.seed)
    e1_def = clean_cal['ltt_exit1_table']['0.01']
    e2_def = clean_cal['ltt_exit2_table']['0.01']
    print(
        f"  Exit1 tau=[{e1_def['tau_low']}, {e1_def['tau_high']}] valid={e1_def['valid']} cal_ee={e1_def['cal_ee_rate']*100:.2f}% | "
        f"Exit2 tau=[{e2_def['tau_low']}, {e2_def['tau_high']}] valid={e2_def['valid']} cal_ee={e2_def['cal_ee_rate']*100:.2f}%",
        flush=True,
    )

    # Prepare datasets & label arrays
    exp13_lock = verify_lock(args.exp13_lock_dir, T2_ROOT / 'exp_1_3_run_logs' / 'attack_log.csv')
    exp13_pcaps = [str(Path(e['file'])) for e in exp13_lock['inputs_pcaps']]
    exp13_y = tmp_y / 'exp_1_3_y.npy'
    np.save(exp13_y, np.frombuffer((args.exp13_lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8))

    # Mandatory Stage 2: Exact 0-diff harness parity check on exp_1_3 BEFORE running full grid
    print('[T3-CLEAN] Stage 2: Running mandatory exp_1_3 harness parity check...', flush=True)
    p_orig = _eval_one_task({
        'dataset': 'exp_1_3', 'variant': 'orig_t3', 'pcaps': exp13_pcaps,
        'y_npy': str(exp13_y), 'max_packets': 512, 'max_buffer_seconds': 10.0, 'at_v2': True,
    })
    ref_e13 = json.loads(EXP13_REF_JSON.read_text(encoding='utf-8'))['configs']['v853_at_v2_q8_0']['overall']
    pm = p_orig['metrics']
    parity = {
        'ref_tp': int(ref_e13['tp']), 'ref_fp': int(ref_e13['fp']), 'ref_tn': int(ref_e13['tn']), 'ref_fn': int(ref_e13['fn']),
        'got_tp': int(pm['tp']), 'got_fp': int(pm['fp']), 'got_tn': int(pm['tn']), 'got_fn': int(pm['fn']),
        'delta_tp': int(pm['tp'] - ref_e13['tp']),
        'delta_fp': int(pm['fp'] - ref_e13['fp']),
        'delta_tn': int(pm['tn'] - ref_e13['tn']),
        'delta_fn': int(pm['fn'] - ref_e13['fn']),
    }
    parity['exact_match'] = all(parity[k] == 0 for k in ('delta_tp', 'delta_fp', 'delta_tn', 'delta_fn'))
    print(f"  [PARITY] exact_match={parity['exact_match']} {parity}", flush=True)
    if not parity['exact_match']:
        raise RuntimeError(f'exp_1_3 harness parity check FAILED: {parity}')

    # Prepare remaining datasets
    exp12_atk = T2_ROOT / 'exp_1_2b_attack_logs' / 'attack_log.csv'
    exp12_lock = verify_lock(args.exp12_lock_dir, exp12_atk if exp12_atk.is_file() else None)
    exp12_pcaps = [str(Path(e['file'])) for e in exp12_lock['inputs_pcaps']]
    exp12_y = tmp_y / 'exp_1_2b_y.npy'
    np.save(exp12_y, np.frombuffer((args.exp12_lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8))

    t4_lock = verify_lock(args.t4_lock_dir, None)
    t4_pcaps = [str(_resolve_locked_pcap(args.t4_lock_dir, e)) for e in t4_lock['inputs_pcaps']]
    t4_y = tmp_y / 't4_blind_8h_y.npy'
    np.save(t4_y, np.frombuffer((args.t4_lock_dir / 'packet_labels.u8').read_bytes(), dtype=np.uint8))

    datasets = [
        {'dataset': 'exp_1_3', 'pcaps': exp13_pcaps, 'y_npy': str(exp13_y), 'max_packets': 512, 'max_buffer_seconds': 10.0, 'at_v2': True},
        {'dataset': 'exp_1_2b', 'pcaps': exp12_pcaps, 'y_npy': str(exp12_y), 'max_packets': 512, 'max_buffer_seconds': 10.0, 'at_v2': True},
        {'dataset': 't4_blind_8h', 'pcaps': t4_pcaps, 'y_npy': str(t4_y), 'max_packets': 1000, 'max_buffer_seconds': 30.0, 'at_v2': False},
    ]
    for ds in load_4ds_specs():
        yp = tmp_y / f"4ds_{ds['name']}_y.npy"
        np.save(yp, ds['y_u8'])
        datasets.append({
            'dataset': f"4ds_{ds['name']}",
            'pcaps': [str(x) for x in ds['pcaps']],
            'y_npy': str(yp),
            'max_packets': 1000,
            'max_buffer_seconds': 30.0,
            'at_v2': False,
        })

    # Launch remaining tasks in parallel (exp_1_3 orig_t3 already computed!)
    tasks = []
    for ds in datasets:
        for var in ('orig_t3', 'clean_6split'):
            if ds['dataset'] == 'exp_1_3' and var == 'orig_t3':
                continue
            t = dict(ds)
            t['variant'] = var
            t['clean_out_dir'] = str(args.out)
            tasks.append(t)

    print(f'[T3-CLEAN] Stage 3: Running {len(tasks)} matched Q8_0 evaluations across {args.workers} workers...', flush=True)
    by_key = {('exp_1_3', 'orig_t3'): p_orig}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_eval_one_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            by_key[(res['dataset'], res['variant'])] = res
            rm = res['metrics']
            print(
                f"  [DONE] {res['dataset']:22s} | {res['variant']:12s} | "
                f"F1={rm['f1']*100:6.3f}% FPR={rm['fpr']*100:6.3f}% EE={res['scorer_exits']['ee_pct']:5.2f}% | {res['wall_seconds']:5.1f}s",
                flush=True,
            )

    comparisons = []
    for ds in datasets:
        dn = ds['dataset']
        ro = by_key[(dn, 'orig_t3')]
        rc = by_key[(dn, 'clean_6split')]
        mo, mc = ro['metrics'], rc['metrics']
        comparisons.append({
            'dataset': dn,
            'orig_t3': ro,
            'clean_6split': rc,
            'delta_tp': int(mc['tp'] - mo['tp']),
            'delta_fp': int(mc['fp'] - mo['fp']),
            'delta_tn': int(mc['tn'] - mo['tn']),
            'delta_fn': int(mc['fn'] - mo['fn']),
            'delta_f1_pp': round((mc['f1'] - mo['f1']) * 100.0, 4),
            'delta_fpr_pp': round((mc['fpr'] - mo['fpr']) * 100.0, 4),
            'delta_ee_pp': round(rc['scorer_exits']['ee_pct'] - ro['scorer_exits']['ee_pct'], 3),
        })

    # Compute pooled 4DS summary for both variants
    pooled_4ds = {}
    for var in ('orig_t3', 'clean_6split'):
        tp = fp = tn = fn = proc = unk = b1 = b2 = b3 = 0
        for c in comparisons:
            if not c['dataset'].startswith('4ds_'):
                continue
            r = c[var]
            m = r['metrics']
            tp += m['tp']; fp += m['fp']; tn += m['tn']; fn += m['fn']
            proc += r['total_processed_packets']; unk += r['unknown_packets']
            b1 += r['scorer_exits']['exit1']; b2 += r['scorer_exits']['exit2']; b3 += r['scorer_exits']['exit3']
        pooled_4ds[var] = {
            'total_processed_packets': proc,
            'labeled_packets': tp + fp + tn + fn,
            'unknown_packets': unk,
            'metrics': _cm_dict(tp, fp, tn, fn),
            'ee_pct': (b1 + b2) / float(max(1, b1 + b2 + b3)) * 100.0,
        }

    # Cleanup temp label arrays
    for f in tmp_y.glob('*.npy'):
        f.unlink(missing_ok=True)
    try:
        tmp_y.rmdir()
    except OSError:
        pass

    orig_cal = json.loads((EDGE_ROOT / 'CONFORMAL_EEFP_CALIBRATION_REPORT.json').read_text(encoding='utf-8'))
    report = {
        'schema': 't3_clean_ltt_ablation_v1',
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'total_wall_seconds': round(time.perf_counter() - t_start, 2),
        'original_t3_calibration_ref': {
            'version': orig_cal['version'],
            'counts': orig_cal['counts'],
            'ltt_exit1_eps_0_01': orig_cal['ltt_exit1']['0.01'],
            'ltt_exit2_eps_0_01': orig_cal['ltt_exit2']['0.01'],
        },
        'clean_6split_calibration': clean_cal,
        'exp_1_3_harness_parity': parity,
        'pooled_4ds': pooled_4ds,
        'comparisons': comparisons,
    }
    jp = args.out / 'T3_CLEAN_LTT_ABLATION.json'
    mp = args.out / 'T3_CLEAN_LTT_ABLATION.md'
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_md(report, mp)
    print(f'[T3-CLEAN DONE] Wrote {jp} and {mp} ({report["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
