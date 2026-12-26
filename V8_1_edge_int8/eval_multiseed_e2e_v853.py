# -*- coding: utf-8 -*-
"""Full End-to-End 3-Seed Stability for V8.5.3 FP32 (Round 2 Review Mục 3.2 / P2.5).

For each seed S in [20261217, 20261218, 20261219] inside an ISOLATED directory
`outputs/multiseed_e2e_v853/seed_<S>/` (ZERO edits to frozen `V8_1_edge_int8/runtime/`):
  1. Stage-1 GAN-VAE benign-only training (`100 epochs`, `patience=10`) via
     `GAN_VAE_IDS_V8_GitHub/training/train_base_ganvae.py`.
  2. Export `vae_encoder.onnx` & `vae_decoder.onnx` (FP32 & Q8_0) + portable `model.pkl`.
  3. Refit benign-only `DiversityExit` (`diversity.pkl` + `diversity_head.onnx`) and
     `QualityExit` (`quality_exit.pkl`) strictly in seed S's latent space `mu` using
     benign-only `datasets/train_benign_edge` + `benign_cal` dev slices (0 attack labels,
     0 GothX, 0 test packets). Groups without sufficient benign support safely fall back to Exit-3.
  4. Calibrate T3 Split-Conformal + LTT heads using the clean 6-split (`delta_exit = 0.025`)
     on `datasets/dev_unlabeled` (`140,000` packets, 0 GothX, 0 test).
  5. Evaluate end-to-end with canonical `run_v8_edge.py` (`V8.5.3 FP32`) on
     `t4_blind_8h` (`1,237,447` packets) and `Exp 1.3` (`194,883` packets).
  6. Report per-seed exact `TP/FP/TN/FN/F1/FPR/MCC/BalAcc/MacRec(8)/EE_engine` and `mean ± SD`.
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import onnx
import torch
from scipy.spatial import cKDTree
from sklearn.covariance import LedoitWolf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
_GH_ENV = os.environ.get('GAN_VAE_GH_ROOT')
if _GH_ENV:
    GH_ROOT = Path(_GH_ENV)
elif (DATN.parent.parent / 'GAN_VAE_IDS_V8_GitHub' / 'datasets').is_dir():
    GH_ROOT = DATN.parent.parent / 'GAN_VAE_IDS_V8_GitHub'
else:
    GH_ROOT = EDGE_ROOT.parent
T2_ROOT = DATN / 'T2_mqtt_testbed'
TRAIN_BASE_PY = GH_ROOT / 'training' / 'train_base_ganvae.py'
BENIGN_DIR = GH_ROOT / 'datasets' / 'train_benign_edge'
DEV_DIR = GH_ROOT / 'datasets' / 'dev_unlabeled'
DEFAULT_OUT = EDGE_ROOT / 'outputs' / 'multiseed_e2e_v853'
SEEDS_DEFAULT = [20261217, 20261218, 20261219]
DEV_PCAP_NAMES = [
    'ids2020_normal_0_30k.pcap',
    'edge_modbus_60k_75k.pcap',
    'edge_temp_60k_75k.pcap',
    'mqttset_benign_120k_140k.pcap',
    'mqttset_malaria_60k_80k.pcap',
    'ids2020_bruteforce_0_15k.pcap',
    'edge_syn_60k_70k.pcap',
    'edge_udp_60k_68k.pcap',
    'edge_http_60k_67k.pcap',
]

if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from quantize_q8_0 import convert_model_to_q8_0
from runtime.early_exit.conformal_eefp import (
    conformal_pvalues,
    consistency_to_uncertainty_score,
    ltt_calibrate_two_thresholds,
    statistical_reserved_count,
)
from runtime.early_exit.diversity import categories
from runtime.early_exit.quality_exit import COLS as QE_COLS, group_keys as qe_group_keys
from runtime.io.packet_io import open_capture
from runtime.io.portable_io import load_portable, save_portable
from t4_feature_extract import extract_pcaps_to_features

SOURCE_RT = GH_ROOT / 'checkpoints' / 'source_v8_eefp' / 'runtime'
sys.path.insert(0, str(SOURCE_RT))
sys.path.insert(0, str(SOURCE_RT / 'vendor'))
from edge_ganvae_baseline_v3 import VAE


class _EncoderMu(nn.Module):
    def __init__(self, vae: VAE):
        super().__init__()
        self.encoder = vae.encoder
        self.mu = vae.mu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mu(self.encoder(x))


class _DivHead(nn.Module):
    def __init__(self, in_dim: int, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _EEFlattenMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32, depth: int = 2):
        super().__init__()
        layers = []
        for i in range(depth):
            layers.append(nn.Linear(in_dim if i == 0 else hidden_dim, 1 if i == depth - 1 else hidden_dim))
            if i < depth - 1:
                layers.append(nn.ReLU())
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(-1)


def _export_onnx_pair(module: nn.Module, in_dim: int, fp32_path: Path, q8_path: Path):
    module.eval()
    dummy = torch.zeros(2, in_dim, dtype=torch.float32)
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    q8_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            module, dummy, str(fp32_path),
            export_params=True, opset_version=17, do_constant_folding=True,
            input_names=['input'], output_names=['output'],
            dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
        )
    onnx.checker.check_model(onnx.load(str(fp32_path)))
    convert_model_to_q8_0(fp32_path, q8_path, block_size=16)


def _transform(raw: np.ndarray, norm: dict) -> np.ndarray:
    return ((np.log1p(raw) - norm['center']) / norm['scale']).astype(np.float32)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> dict:
    p = tp + fn
    n = tn + fp
    rec = tp / p if p else 0.0
    tnr = tn / n if n else 0.0
    fpr = fp / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'precision': float(prec), 'recall': float(rec), 'f1': float(f1),
        'fpr': float(fpr), 'balanced_accuracy': float(0.5 * (rec + tnr)), 'mcc': float(mcc),
    }


def _score_csv(pred_csv: Path, y_true: np.ndarray, pkt_tids: np.ndarray = None, attack_table: list = None) -> dict:
    n = len(y_true)
    preds = np.empty(n, dtype=np.uint8)
    with pred_csv.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        ip = hdr.index('operational_attack')
        idx = 0
        for row in rdr:
            preds[idx] = 1 if int(row[ip]) == 1 else 0
            idx += 1
    assert idx == n
    valid = y_true != 255
    yt, yp = y_true[valid], preds[valid]
    out = _metrics_from_counts(
        int(np.sum((yt == 1) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 0))),
        int(np.sum((yt == 1) & (yp == 0))),
    )
    if pkt_tids is not None and attack_table:
        recs = []
        for tid_idx, _ in enumerate(attack_table, start=1):
            m = valid & (y_true == 1) & (pkt_tids == tid_idx)
            cnt = int(np.sum(m))
            if cnt > 0:
                recs.append(float(np.sum(preds[m] == 1) / cnt))
        out['macro_recall_by_attack'] = float(np.mean(recs)) if recs else None
    return out


def _audit_refit_vs_dev_overlap(benign_dir: Path, dev_dir: Path, dev_names: list) -> dict:
    """Programmatically verify exact (timestamp, SHA-256(bytes)) overlap between refit & dev PCAPs."""
    refit_pcaps = sorted(benign_dir.glob('*.pcap'))
    refit_exact = set()
    refit_by_hash = {}
    refit_count = 0
    for fp in refit_pcaps:
        with fp.open('rb') as f:
            _, pkts, _ = open_capture(f)
            for ts, pkt in pkts:
                t = float(ts)
                h = hashlib.sha256(bytes(pkt)).hexdigest()
                refit_exact.add((round(t, 6), h))
                refit_by_hash.setdefault(h, []).append(t)
                refit_count += 1

    dev_exact_hits = 0
    shared_hashes = set()
    min_dt = None
    dev_count = 0
    for nm in dev_names:
        fp = dev_dir / nm
        with fp.open('rb') as f:
            _, pkts, _ = open_capture(f)
            for ts, pkt in pkts:
                t = float(ts)
                h = hashlib.sha256(bytes(pkt)).hexdigest()
                if (round(t, 6), h) in refit_exact:
                    dev_exact_hits += 1
                if h in refit_by_hash:
                    shared_hashes.add(h)
                    dt = min(abs(t - tr) for tr in refit_by_hash[h])
                    if min_dt is None or dt < min_dt:
                        min_dt = dt
                dev_count += 1

    return {
        'definition': 'Exact overlap counts identical (timestamp_rounded_1us, SHA-256(raw_bytes)) packet records.',
        'refit_pcaps_count': len(refit_pcaps),
        'dev_pcaps_count': len(dev_names),
        'refit_packets': int(refit_count),
        'dev_packets': int(dev_count),
        'exact_ts_and_bytes_overlap': int(dev_exact_hits),
        'payload_only_unique_hashes': int(len(shared_hashes)),
        'min_time_delta_seconds_among_same_bytes': round(float(min_dt), 3) if min_dt is not None else None,
    }


def _collect_benign_raw_for_refit() -> tuple:
    """Strictly benign source PCAPs ONLY (`train_benign_edge`, 0 overlap with `dev_unlabeled` T3 pool)."""
    pcaps = sorted(BENIGN_DIR.glob('*.pcap'))
    pcap_names = [fp.name for fp in pcaps]
    assert set(pcap_names).isdisjoint(set(DEV_PCAP_NAMES)), (
        f'Refit pool overlaps dev_unlabeled: {set(pcap_names) & set(DEV_PCAP_NAMES)}'
    )
    specs = [(fp, 0, 0) for fp in pcaps]
    X_raw, _ = extract_pcaps_to_features(specs, window_size=1000)
    return np.ascontiguousarray(X_raw, dtype=np.float32), pcap_names


def _refit_diversity_and_quality(
    vae: VAE,
    bundle: dict,
    X_ben_raw: np.ndarray,
    ref_div: dict,
    ref_qe: dict,
    seed: int,
    pkg_rt: Path,
):
    """Refit DiversityExit & QualityExit strictly on benign data inside seed's latent space."""
    rng = np.random.default_rng(seed)
    norm = bundle['normalizer']
    view = X_ben_raw.copy()
    view[:, 56:] = 0.0
    x_norm = _transform(view, norm)

    vae.eval()
    mus, recs = [], []
    with torch.inference_mode():
        for st in range(0, len(x_norm), 8192):
            xb = torch.from_numpy(x_norm[st:st + 8192])
            mu = vae.mu(vae.encoder(xb))
            xh = vae.decoder(mu)
            mus.append(mu.numpy())
            recs.append(np.log1p((xh - xb).square().mean(1).numpy()))
    mu_all = np.concatenate(mus, axis=0).astype(np.float32)
    rec_all = np.concatenate(recs, axis=0).astype(np.float64)
    h_all = np.c_[mu_all, np.log1p((x_norm * x_norm).mean(1)), np.log1p(np.abs(x_norm).max(1))].astype(np.float32)

    # 80/20 split for train/cal inside benign refit pool
    n = len(X_ben_raw)
    perm = rng.permutation(n)
    tr_mask = np.zeros(n, dtype=bool)
    tr_mask[perm[:int(0.8 * n)]] = True
    ca_mask = ~tr_mask

    # Train lightweight diversity_head predicting log(rec)
    hc = h_all[tr_mask].mean(axis=0).astype(np.float32)
    hs = np.maximum(h_all[tr_mask].std(axis=0), 1e-3).astype(np.float32)
    y_log_rec = np.log(np.maximum(rec_all, 1e-8)).astype(np.float32)

    torch.manual_seed(seed)
    head = _DivHead(h_all.shape[1], width=int(ref_div.get('width', 32)))
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    h_tr = torch.from_numpy(np.clip((h_all[tr_mask] - hc) / hs, -20.0, 20.0))
    y_tr = torch.from_numpy(y_log_rec[tr_mask]).unsqueeze(1)
    ldr = DataLoader(TensorDataset(h_tr, y_tr), batch_size=512, shuffle=True)
    head.train()
    for _ in range(12):
        for hb, yb in ldr:
            opt.zero_grad(set_to_none=True)
            loss = (head(hb) - yb).square().mean()
            loss.backward()
            opt.step()
    head.eval()
    with torch.inference_mode():
        pred_ca = head(torch.from_numpy(np.clip((h_all[ca_mask] - hc) / hs, -20.0, 20.0))).numpy().ravel()
    resid_ca = y_log_rec[ca_mask] - pred_ca
    global_eb = float(np.quantile(resid_ca, 0.995))

    # Refit Diversity groups matching ref_div schema
    cat_all = categories(X_ben_raw)
    new_groups = {}
    for k, ref_st in ref_div['groups'].items():
        cols = np.asarray(ref_st['cols'], dtype=int)
        ix_tr = np.flatnonzero(tr_mask & (cat_all == k))
        ix_ca = np.flatnonzero(ca_mask & (cat_all == k))
        if len(ix_tr) < 30 or len(ix_ca) < 15:
            continue
        r_tr = X_ben_raw[ix_tr]
        r_ca = X_ben_raw[ix_ca]
        l_tr = np.log1p(r_tr[:, cols])
        center = np.median(l_tr, axis=0).astype(np.float32)
        scale = np.maximum(np.quantile(l_tr, 0.99, axis=0) - np.quantile(l_tr, 0.01, axis=0), 1.0).astype(np.float32)
        q_tr = (l_tr - center) / scale
        q_ca = (np.log1p(r_ca[:, cols]) - center) / scale
        knn = cKDTree(q_tr)
        near_cut = float(max(np.quantile(knn.query(q_ca, k=1, workers=1)[0], 0.99), 1e-3))

        mu_tr_g = mu_all[ix_tr].astype(np.float64)
        mu_ca_g = mu_all[ix_ca].astype(np.float64)
        lw = LedoitWolf().fit(mu_tr_g)
        ev, ec = np.linalg.eigh(lw.covariance_)
        ev = np.maximum(ev, max(1e-6, float(ev.max()) * 0.01))
        prec = ((ec / ev) @ ec.T).astype(np.float32)
        mu_c = lw.location_.astype(np.float32)
        dc = mu_ca_g - mu_c
        maha_ca = np.maximum(np.einsum('ij,jk,ik->i', dc, prec, dc), 0.0)
        maha_cut = float(max(np.quantile(maha_ca, 0.99), 1.0))
        rec_cut = float(max(np.quantile(rec_all[ix_ca], 0.99), 1e-5))

        with torch.inference_mode():
            h_g = torch.from_numpy(np.clip((h_all[ix_ca] - hc) / hs, -20.0, 20.0))
            pr_g = head(h_g).numpy().ravel()
        eb_g = float(np.quantile(y_log_rec[ix_ca] - pr_g, 0.995))

        cmask = (np.ptp(r_tr, axis=0) <= 1e-12)
        const_cols = np.flatnonzero(cmask).astype(int)
        const_vals = r_tr[0, cmask].astype(np.float32) if len(const_cols) else np.empty(0, dtype=np.float32)

        new_groups[int(k)] = {
            'cols': cols,
            'center': center,
            'scale': scale,
            'knn': knn,
            'near_cut': near_cut,
            'mu_center': mu_c,
            'precision': prec,
            'maha_cut': maha_cut,
            'rec_cut': rec_cut,
            'constant_cols': const_cols,
            'constant_values': const_vals,
            'train_rows': int(len(ix_tr)),
            'cal_rows': int(len(ix_ca)),
            'error_bound': eb_g,
        }

    src_sha = _sha256(pkg_rt / 'artifacts' / 'model.pkl')
    div_art = {
        'seed': int(seed),
        'width': int(ref_div.get('width', 32)),
        'head_center': hc,
        'head_scale': hs,
        'development_loss': float(np.mean(resid_ca ** 2)),
        'epochs': 12,
        'error_bound': global_eb,
        'log_reconstruction_target': True,
        'groups': new_groups,
        'source_model_sha256': src_sha,
        'split_source_sha256': src_sha,
        'tls_radius_policy': 'refit_benign_only_multiseed',
    }
    save_portable(div_art, pkg_rt / 'artifacts' / 'diversity.pkl')
    _export_onnx_pair(
        head, h_all.shape[1],
        pkg_rt / 'models' / 'fp32' / 'diversity_head.onnx',
        pkg_rt / 'models' / 'int8_ptq_mixed' / 'diversity_head.onnx',
    )

    # Refit QualityExit groups strictly on benign data
    q_keys = qe_group_keys(X_ben_raw)
    qe_rep = np.c_[mu_all, np.log1p(X_ben_raw[:, QE_COLS])].astype(np.float32)
    qe_groups = {}
    for gk in ref_qe['groups']:
        ix_tr = np.flatnonzero(tr_mask & (q_keys == gk))
        ix_ca = np.flatnonzero(ca_mask & (q_keys == gk))
        if len(ix_tr) < 30 or len(ix_ca) < 15:
            continue
        c_g = qe_rep[ix_tr].mean(axis=0).astype(np.float32)
        s_g = np.maximum(qe_rep[ix_tr].std(axis=0), 1e-3).astype(np.float32)
        z_tr = (qe_rep[ix_tr] - c_g) / s_g
        z_ca = (qe_rep[ix_ca] - c_g) / s_g
        tree = cKDTree(z_tr)
        d_ca = tree.query(z_ca, k=3, workers=1)[0][:, -1]
        cut = float(max(np.quantile(d_ca, 0.99), 1e-3))
        rr = X_ben_raw[ix_tr]
        cm = (np.ptp(rr, axis=0) <= 1e-12)
        cc = np.flatnonzero(cm).astype(int)
        cv = rr[0, cm].astype(np.float32) if len(cc) else np.empty(0, dtype=np.float32)
        qe_groups[int(gk)] = {
            'center': c_g, 'scale': s_g, 'tree': tree, 'cut': cut,
            'constant_cols': cc, 'constant_values': cv,
        }
    qe_art = {
        'groups': qe_groups,
        'source_sha256': src_sha,
        'benign_only': True,
        'neural_weights_changed': False,
    }
    save_portable(qe_art, pkg_rt / 'artifacts' / 'quality_exit.pkl')
    return len(new_groups), len(qe_groups)


# Subprocess worker executed inside isolated seed edge_pkg to collect dev traces & train T3 clean-6split
_COLLECT_AND_T3_SCRIPT = r"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import onnx

os.environ['V8_PRECISION'] = 'fp32'
os.environ['V8_ORT_THREADS'] = '1'
os.environ['MKL_CBWR'] = 'COMPATIBLE'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

pkg_root = Path(sys.argv[1])
dev_dir = Path(sys.argv[2])
seed = int(sys.argv[3])
out_meta = Path(sys.argv[4])

sys.path.insert(0, str(pkg_root))
from quantize_q8_0 import convert_model_to_q8_0
from runtime.early_exit.early_diverse import EarlyDiverseIDS
from runtime.early_exit.conformal_eefp import conformal_pvalues, consistency_to_uncertainty_score, ltt_calibrate_two_thresholds, statistical_reserved_count
from runtime.early_exit.eefp_predictor import FEATURE_NAMES, EXIT2_FEATURE_NAMES, _sigmoid
from runtime.io.packet_io import open_capture
from runtime.io.portable_io import save_portable
from runtime.io.session_stream import SessionBuffer

DEV_ORDER = [
    ('ids2020_normal_0_30k.pcap', 'benign_cal', 30000),
    ('edge_modbus_60k_75k.pcap', 'benign_cal', 15000),
    ('edge_temp_60k_75k.pcap', 'benign_cal', 15000),
    ('mqttset_benign_120k_140k.pcap', 'benign_cal', 20000),
    ('mqttset_malaria_60k_80k.pcap', 'unlabeled_stream', 20000),
    ('ids2020_bruteforce_0_15k.pcap', 'unlabeled_stream', 15000),
    ('edge_syn_60k_70k.pcap', 'unlabeled_stream', 10000),
    ('edge_udp_60k_68k.pcap', 'unlabeled_stream', 8000),
    ('edge_http_60k_67k.pcap', 'unlabeled_stream', 7000),
]

np.random.seed(seed)
torch.manual_seed(seed)

engine = EarlyDiverseIDS(adaptation=True, eefp_enabled=False, seed=seed)
engine.preserve_unverified_source_alerts = True
engine.early_exit = True
engine.collect_eefp_records = True
engine.adaptive_behavior = True
stream = SessionBuffer(engine, max_wait_seconds=30.0, session_mode='guard', early_session_alerts=True, early_probe_policy='event', adaptive_behavior=True)

cols = {k: [] for k in ['X','X2','y1','y2','y3','score1','score2','exit3_rescuable','own_risk','definite_attack','definite_normal','core_allowed','media_eligible','normal_ok','is_benign_cal','win_in_stream','slice_id']}
BOUNDS = [0.0, 0.45, 0.58, 0.70, 0.82, 0.92, 1.0]
next_id = 0
clock_base = 0.0
for fi, (fname, role, expected) in enumerate(DEV_ORDER):
    fp = dev_dir / fname
    is_ben = 1 if role == 'benign_cal' else 0
    engine.collected_windows.clear()
    first_ts = None
    local = 0
    with fp.open('rb') as f:
        link, pkts, _ = open_capture(f)
        for ts, pkt in pkts:
            if first_ts is None:
                first_ts = float(ts)
            clock = max(stream.watermark, clock_base + max(0.0, float(ts) - first_ts))
            meta = dict(file_index=fi, local_packet_index=local, epoch_time=float(ts))
            stream.push_packet(pkt, link, next_id, clock, meta)
            next_id += 1
            local += 1
    stream.finish_input()
    clock_base = stream.watermark + 1.0
    w_list = engine.collected_windows
    rows_s = {k: [] for k in cols if k not in ('is_benign_cal','win_in_stream','slice_id')}
    w_ids = []
    for wi, rec in enumerate(w_list):
        ln = len(rec['y1'])
        rows_s['X'].append(rec['features'])
        rows_s['X2'].append(rec['features2'])
        for k in rows_s:
            if k not in ('X', 'X2'):
                rows_s[k].append(rec[k])
        w_ids.append(np.full(ln, wi, dtype=np.int32))
    total_s = sum(len(a) for a in rows_s['X'])
    cuts = [int(round(total_s * b)) for b in BOUNDS]
    cuts[0], cuts[-1] = 0, total_s
    sid = np.zeros(total_s, dtype=np.uint8)
    for j in range(6):
        sid[cuts[j]:cuts[j+1]] = j
    for k in rows_s:
        cols[k].append(np.concatenate(rows_s[k], axis=0))
    cols['is_benign_cal'].append(np.full(total_s, is_ben, dtype=np.uint8))
    cols['win_in_stream'].append(np.concatenate(w_ids, axis=0))
    cols['slice_id'].append(sid)

data = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
X = data['X'].astype(np.float32)
X2 = data['X2'].astype(np.float32)
X_hist = np.concatenate([X, X2], axis=1).astype(np.float32)
y1, y2, y3 = data['y1'].astype(bool), data['y2'].astype(bool), data['y3'].astype(bool)
s1, s2 = data['score1'].astype(np.float64), data['score2'].astype(np.float64)
ex3_res = data['exit3_rescuable'].astype(bool)
own_risk = data['own_risk'].astype(bool)
def_atk = data['definite_attack'].astype(bool)
def_norm = data['definite_normal'].astype(bool)
core_ok = data['core_allowed'].astype(bool)
media_el = data['media_eligible'].astype(bool)
normal_ok = data['normal_ok'].astype(bool)
is_ben = data['is_benign_cal'].astype(bool)
sid = data['slice_id']

tr, es_val, s2_all, ltt1_m, ltt2_m, hold_m = [sid == j for j in range(6)]
conf_cal = s2_all & is_ben
s_cal_1 = np.sort(s1[conf_cal & (~def_atk) & (~y1)]).astype(np.float64)
s_cal_2 = np.sort(s2[conf_cal & (~def_atk) & (~y2)]).astype(np.float64)

c1 = X[tr].mean(axis=0).astype(np.float32)
sc1 = np.maximum(X[tr].std(axis=0), 1e-3).astype(np.float32)
c2 = X_hist[tr].mean(axis=0).astype(np.float32)
sc2 = np.maximum(X_hist[tr].std(axis=0), 1e-3).astype(np.float32)

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        return self.mlp(x).squeeze(-1)

def fit_mlp(Xtr, ytr, Xva, yva, sd):
    torch.manual_seed(sd)
    m = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    bce = nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))
    best_l, best_st = float('inf'), None
    for ep in range(25):
        m.train()
        perm = torch.randperm(len(xt))
        for st in range(0, len(xt), 1024):
            ix = perm[st:st+1024]
            opt.zero_grad(set_to_none=True)
            loss = bce(m(xt[ix]), yt[ix])
            loss.backward()
            opt.step()
        m.eval()
        with torch.inference_mode():
            vl = float(bce(m(xv), yv).item())
        if vl < best_l:
            best_l = vl
            best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_st)
    m.eval()
    return m

def exp_onnx(m, d, name):
    fp = pkg_root / 'runtime' / 'models' / 'fp32' / name
    q8 = pkg_root / 'runtime' / 'models' / 'int8_ptq_mixed' / name
    with torch.inference_mode():
        torch.onnx.export(m, torch.zeros(2, d), str(fp), export_params=True, opset_version=17, do_constant_folding=True, input_names=['input'], output_names=['output'], dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}})
    onnx.checker.check_model(onnx.load(str(fp)))
    convert_model_to_q8_0(fp, q8, block_size=16)

X1_tr = np.clip((X[tr] - c1) / sc1, -20.0, 20.0)
X1_es = np.clip((X[es_val] - c1) / sc1, -20.0, 20.0)
X2_tr = np.clip((X_hist[tr] - c2) / sc2, -20.0, 20.0)
X2_es = np.clip((X_hist[es_val] - c2) / sc2, -20.0, 20.0)

m1 = fit_mlp(X1_tr, (y1 == y3)[tr], X1_es, (y1 == y3)[es_val], seed)
m2 = fit_mlp(X2_tr, (y2 == y3)[tr], X2_es, (y2 == y3)[es_val], seed + 17)
exp_onnx(m1, X.shape[1], 'eefp_exit1_conformal.onnx')
exp_onnx(m2, X_hist.shape[1], 'eefp_exit2_conformal.onnx')

with torch.inference_mode():
    p1_l1 = _sigmoid(m1(torch.from_numpy(np.clip((X[ltt1_m] - c1) / sc1, -20.0, 20.0))).numpy())
    p1_l2 = _sigmoid(m1(torch.from_numpy(np.clip((X[ltt2_m] - c1) / sc1, -20.0, 20.0))).numpy())
    p2_l2 = _sigmoid(m2(torch.from_numpy(np.clip((X_hist[ltt2_m] - c2) / sc2, -20.0, 20.0))).numpy())

pv1_l1 = conformal_pvalues(s1[ltt1_m], s_cal_1)
pv1_l2 = conformal_pvalues(s1[ltt2_m], s_cal_1)
pv2_l2 = conformal_pvalues(s2[ltt2_m], s_cal_2)

alpha, eps, delta_exit, eta = 0.01, 0.01, 0.025, 0.10
eps_grid = [0.002, 0.005, 0.01, 0.02, 0.05]

def _exit1_allow(m, pv):
    allow_n = (~y1[m]) & (~def_atk[m]) & ((pv > alpha) | def_norm[m])
    at_resc = (core_ok[m] | media_el[m]) & (~def_atk[m])
    allow_a = y1[m] & (~at_resc) & ((pv <= alpha) | def_atk[m])
    return allow_n, allow_a

def _exit2_allow(m, pv, sub):
    ym = y2[m][sub]
    da = def_atk[m][sub]
    ow = own_risk[m][sub]
    no = normal_ok[m][sub]
    er = ex3_res[m][sub]
    pv_s = pv[sub]
    allow_n = (~ym) & (~da) & (~ow) & ((pv_s > alpha) | no)
    allow_a = ym & (~er) & ((pv_s <= alpha) | da)
    return allow_n, allow_a

u1_l1 = consistency_to_uncertainty_score(y1[ltt1_m], p1_l1)
an1_l1, aa1_l1 = _exit1_allow(ltt1_m, pv1_l1)
ltt1 = ltt_calibrate_two_thresholds(u1_l1, y3[ltt1_m], an1_l1, aa1_l1, eps_grid, delta=delta_exit)

d1 = ltt1[f'{eps:.4g}']
u1_l2 = consistency_to_uncertainty_score(y1[ltt2_m], p1_l2)
an1_l2, aa1_l2 = _exit1_allow(ltt2_m, pv1_l2)
ex1_on_l2 = (an1_l2 & (u1_l2 <= d1['tau_low'])) | (aa1_l2 & (u1_l2 >= d1['tau_high']))
unres = ~ex1_on_l2

u2_l2 = consistency_to_uncertainty_score(y2[ltt2_m], p2_l2)
an2_l2, aa2_l2 = _exit2_allow(ltt2_m, pv2_l2, unres)
ltt2 = ltt_calibrate_two_thresholds(u2_l2[unres], y3[ltt2_m][unres], an2_l2, aa2_l2, eps_grid, delta=delta_exit)

art = {
    'version': 't3_conformal_clean_6split_multiseed',
    'attack_labels_used': 0,
    'target_definition': 'consistency with Exit-3 (no attack labels)',
    'default_alpha': alpha, 'default_epsilon': eps, 'delta': 0.05, 'delta_per_exit': delta_exit, 'reserved_eta': eta,
    'in_dim': int(X.shape[1]), 'hidden_dim': 32, 'depth': 2,
    'feature_names': list(FEATURE_NAMES), 'feature_center': c1, 'feature_scale': sc1,
    'conformal_s_cal_exit1': s_cal_1, 'ltt_table_exit1': ltt1,
    'exit2': {
        'in_dim': int(X_hist.shape[1]), 'hidden_dim': 32, 'depth': 2, 'use_history': True,
        'feature_names': list(FEATURE_NAMES) + list(EXIT2_FEATURE_NAMES),
        'feature_center': c2, 'feature_scale': sc2,
        'conformal_s_cal_exit2': s_cal_2, 'ltt_table_exit2': ltt2,
    },
    'reserved_window_1000': statistical_reserved_count(1000, eta=eta, delta=0.05),
    'reserved_window_256': statistical_reserved_count(256, eta=eta, delta=0.05),
    'dev_streams': [d[0] for d in DEV_ORDER],
}
save_portable(art, pkg_root / 'runtime' / 'artifacts' / 'eefp_conformal.pkl')
out_meta.write_text(json.dumps({
    'n_dev_rows': int(len(X)),
    'ltt1_default': ltt1[f'{eps:.4g}'],
    'ltt2_default': ltt2[f'{eps:.4g}'],
    'unresolved_for_ltt2': int(unres.sum()),
}, indent=2), encoding='utf-8')
"""


def _load_eval_specs():
    # t4_blind_8h
    lock_t4 = json.loads((T2_ROOT / 't4_blind_8h_eval_rpi4' / 'LOCK.json').read_text(encoding='utf-8'))
    unpacked = EDGE_ROOT / 'outputs' / 't4_blind_8h_unpacked'
    t4_pcaps = [
        (unpacked / 'pcaps' / 'benign' / ent['name']) if ent.get('role') == 'benign' else (unpacked / 'pcaps' / ent['name'])
        for ent in lock_t4['inputs_pcaps']
    ]
    t4_spec = {
        'pcaps': t4_pcaps,
        'y_true': np.fromfile(unpacked / 'locked' / 'packet_labels.u8', dtype=np.uint8),
        'pkt_tids': np.fromfile(unpacked / 'locked' / 'packet_type_ids.u8', dtype=np.uint8),
        'attack_table': list(lock_t4['attack_type_table']),
    }
    # Exp 1.3
    lock_13 = json.loads((T2_ROOT / 'exp_1_3_locked' / 'LOCK.json').read_text(encoding='utf-8'))
    e13_spec = {
        'pcaps': [T2_ROOT / 'exp_1_3_run_logs' / 'exp_1_3_wlan0.pcap'],
        'y_true': np.fromfile(T2_ROOT / 'exp_1_3_locked' / 'packet_labels.u8', dtype=np.uint8),
        'pkt_tids': np.fromfile(T2_ROOT / 'exp_1_3_locked' / 'packet_type_ids.u8', dtype=np.uint8),
        'attack_table': list(lock_13['attack_type_table']),
    }
    return t4_spec, e13_spec


def _agg(vals: list) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        'mean': round(float(np.mean(a)), 6),
        'sd': round(float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, 6),
        'min': round(float(np.min(a)), 6),
        'max': round(float(np.max(a)), 6),
    }


def _render_md(rep: dict) -> str:
    lines = [
        '# Full End-to-End 3-Seed Stability (`V8.5.3 FP32`, max `100` Epochs `patience=10`, Zero-Overlap Refit + Clean 6-Split T3)',
        '',
        f"- **Created (UTC):** `{rep['created_at_utc']}`",
        f"- **Seeds:** `{rep['seeds']}` | **Training:** Stage-1 GAN-VAE `epochs_max=100, patience=10` (benign-only `50,000` Edge pkts) → ONNX export → benign-only Diversity/Quality refit (`train_benign_edge` ONLY, `50,000` pkts, `0` overlap with `dev_unlabeled`) → clean 6-split T3 (`δ_exit=0.025`, `140,000` pkts) → canonical `run_v8_edge.py` (`V8.5.3 FP32`).",
        f"- **Note:** Original frozen checkpoint (`seed=104`) trained on full `DNN_EDGE_PCAP` (~1.2 GB). These 3 seeds train end-to-end from the portable `50,000`-packet benign Edge slice set with strict zero-overlap between refit and T3 Conformal/LTT calibration.",
        '',
        '## Per-Seed Results',
        '',
        '| Seed | Best / Run Ep | Val MSE | Threshold | Refit Grps (Div/QE) | `t4_blind_8h` F1 | FPR | MCC | `Exp 1.3` F1 | FPR | MCC |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for s in rep['per_seed']:
        t4, e13 = s['t4_blind_8h'], s['exp_1_3']
        rg = s['refit_groups']
        lines.append(
            f"| `{s['seed']}` | {s['base_ganvae']['best_epoch']}/{s['base_ganvae']['epochs_run']} "
            f"| {s['base_ganvae']['best_val_mse']:.7f} | {s['base_ganvae']['threshold']:.4f} "
            f"| {rg['diversity']}/{rg['quality_exit']} "
            f"| {t4['f1']*100:.3f}% | {t4['fpr']*100:.3f}% | {t4['mcc']:.4f} "
            f"| {e13['f1']*100:.3f}% | {e13['fpr']*100:.3f}% | {e13['mcc']:.4f} |"
        )
    lines += [
        '',
        '## Aggregate (`mean ± SD`, `n = 3`)',
        '',
        '| Dataset | F1 (mean ± SD) | FPR (mean ± SD) | MCC (mean ± SD) | Recall (mean ± SD) |',
        '|---|---:|---:|---:|---:|',
    ]
    for ds in ('t4_blind_8h', 'exp_1_3'):
        ag = rep['aggregate'][ds]
        lines.append(
            f"| `{ds}` | {ag['f1']['mean']*100:.3f}% ± {ag['f1']['sd']*100:.3f}% "
            f"| {ag['fpr']['mean']*100:.3f}% ± {ag['fpr']['sd']*100:.3f}% "
            f"| {ag['mcc']['mean']:.4f} ± {ag['mcc']['sd']:.4f} "
            f"| {ag['recall']['mean']*100:.3f}% ± {ag['recall']['sd']*100:.3f}% |"
        )
    lines.append('')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS_DEFAULT)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--keep-artifacts', action='store_true')
    p.add_argument('--reuse-stage1', action='store_true', help='Reuse completed Steps 1-3 artifacts if already present on disk')
    p.add_argument('--refresh-overlap-audit', action='store_true', help='Recompute programmatic refit-vs-dev PCAP overlap audit and update existing JSON/MD (no retraining)')
    args = p.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.refresh_overlap_audit:
        jp = out / 'MULTISEED_E2E_V853.json'
        mp = out / 'MULTISEED_E2E_V853.md'
        rep = json.loads(jp.read_text(encoding='utf-8'))
        oa = _audit_refit_vs_dev_overlap(BENIGN_DIR, DEV_DIR, DEV_PCAP_NAMES)
        rep['overlap_audit'] = oa
        rep['refit_vs_dev_packet_overlap'] = int(oa['exact_ts_and_bytes_overlap'])
        jp.write_text(json.dumps(rep, indent=2), encoding='utf-8')
        mp.write_text(_render_md(rep), encoding='utf-8')
        print(f'[OVERLAP AUDIT] exact={oa["exact_ts_and_bytes_overlap"]} | payload_hashes={oa["payload_only_unique_hashes"]} | min_dt={oa["min_time_delta_seconds_among_same_bytes"]}s | refit={oa["refit_packets"]:,} | dev={oa["dev_packets"]:,}', flush=True)
        return
    t_all = time.perf_counter()

    ref_div = load_portable(EDGE_ROOT / 'runtime' / 'artifacts' / 'diversity.pkl')
    ref_qe = load_portable(EDGE_ROOT / 'runtime' / 'artifacts' / 'quality_exit.pkl')
    t4_spec, e13_spec = _load_eval_specs()

    print('[MULTISEED] Computing programmatic refit-vs-dev overlap audit...', flush=True)
    overlap_audit = _audit_refit_vs_dev_overlap(BENIGN_DIR, DEV_DIR, DEV_PCAP_NAMES)
    assert overlap_audit['exact_ts_and_bytes_overlap'] == 0, f'Unexpected overlap: {overlap_audit}'
    print(f'[MULTISEED] Extracting benign-only refit pool (train_benign_edge ONLY, exact_overlap={overlap_audit["exact_ts_and_bytes_overlap"]})...', flush=True)
    X_ben_raw, refit_pcap_names = _collect_benign_raw_for_refit()
    print(f'[MULTISEED] Benign refit pool: {len(X_ben_raw):,} packets from {len(refit_pcap_names)} PCAPs (0 overlap with dev_unlabeled)', flush=True)

    import concurrent.futures
    import threading
    _refit_lock = threading.Lock()

    def _run_one_seed(seed: int) -> dict:
        st0 = time.perf_counter()
        sd_dir = out / f'seed_{seed}'
        base_out = sd_dir / 'base_ganvae'
        pkg_root = sd_dir / 'edge_pkg'
        pkg_rt = pkg_root / 'runtime'
        have_s13 = (
            args.reuse_stage1
            and (base_out / 'ganvae_base_meta.json').is_file()
            and (pkg_rt / 'artifacts' / 'quality_exit.pkl').is_file()
            and (pkg_rt / 'artifacts' / 'diversity.pkl').is_file()
        )
        if have_s13:
            base_meta = json.loads((base_out / 'ganvae_base_meta.json').read_text(encoding='utf-8'))
            n_div = len(load_portable(pkg_rt / 'artifacts' / 'diversity.pkl')['groups'])
            n_qe = len(load_portable(pkg_rt / 'artifacts' / 'quality_exit.pkl')['groups'])
            print(f'=== [SEED {seed}] Reusing completed Steps 1-3 (div={n_div}, qe={n_qe}) ===', flush=True)
        else:
            if sd_dir.exists():
                shutil.rmtree(sd_dir)
            print(f'\n=== [SEED {seed}] Step 1/5: Train Stage-1 GAN-VAE ({args.epochs} ep, patience={args.patience}) ===', flush=True)
            subprocess.check_call([
                sys.executable, str(TRAIN_BASE_PY),
                '--data-dir', str(BENIGN_DIR),
                '--epochs', str(args.epochs),
                '--patience', str(args.patience),
                '--seed', str(seed),
                '--out', str(base_out),
            ])
            base_meta = json.loads((base_out / 'ganvae_base_meta.json').read_text(encoding='utf-8'))
            bundle = joblib.load(base_out / 'model.joblib')

            print(f'=== [SEED {seed}] Step 2/5: Copy isolated runtime & export VAE ONNX (FP32 + Q8_0) ===', flush=True)
            shutil.copytree(EDGE_ROOT / 'runtime', pkg_rt)
            shutil.copy2(EDGE_ROOT / 'run_v8_edge.py', pkg_root / 'run_v8_edge.py')
            shutil.copy2(EDGE_ROOT / 'config.yaml', pkg_root / 'config.yaml')
            shutil.copy2(EDGE_ROOT / 'quantize_q8_0.py', pkg_root / 'quantize_q8_0.py')

            with _refit_lock:
                vae = VAE(71, int(bundle['latent']))
                vae.load_state_dict(bundle['model'])
                vae.eval()
                _export_onnx_pair(
                    _EncoderMu(vae), 71,
                    pkg_rt / 'models' / 'fp32' / 'vae_encoder.onnx',
                    pkg_rt / 'models' / 'int8_ptq_mixed' / 'vae_encoder.onnx',
                )
                _export_onnx_pair(
                    vae.decoder, int(bundle['latent']),
                    pkg_rt / 'models' / 'fp32' / 'vae_decoder.onnx',
                    pkg_rt / 'models' / 'int8_ptq_mixed' / 'vae_decoder.onnx',
                )
                portable_model = {k: v for k, v in bundle.items() if k != 'model'}
                save_portable(portable_model, pkg_rt / 'artifacts' / 'model.pkl')

                print(f'=== [SEED {seed}] Step 3/5: Refit benign-only DiversityExit & QualityExit (train_benign_edge only) ===', flush=True)
                n_div, n_qe = _refit_diversity_and_quality(vae, bundle, X_ben_raw, ref_div, ref_qe, seed, pkg_rt)
                assert n_div >= 1 and n_qe >= 1, f'Seed {seed} produced empty refit groups: div={n_div}, qe={n_qe}'
                print(f'  [SEED {seed}] Refit groups: diversity={n_div}, quality_exit={n_qe}', flush=True)

        print(f'=== [SEED {seed}] Step 4/5: Collect dev traces & calibrate T3 clean 6-split ===', flush=True)
        t3_meta_path = sd_dir / 't3_meta.json'
        subprocess.check_call([sys.executable, '-c', _COLLECT_AND_T3_SCRIPT, str(pkg_root), str(DEV_DIR), str(seed), str(t3_meta_path)])
        t3_meta = json.loads(t3_meta_path.read_text(encoding='utf-8'))

        print(f'=== [SEED {seed}] Step 5/5: Evaluate V8.5.3 FP32 on t4_blind_8h & Exp 1.3 ===', flush=True)
        no_freeze = sd_dir / '_no_freeze.json'
        common_flags = [
            '--precision', 'fp32', '--ort-threads', '1',
            '--conformal-eefp', '--adaptive-behavior', '--at-v2', '--continuous-stream',
            '--max-packets', '512', '--max-buffer-seconds', '10.0',
            '--freeze-marker', str(no_freeze),
        ]
        ev_t4 = sd_dir / 'eval_t4'
        subprocess.check_call([
            sys.executable, str(pkg_root / 'run_v8_edge.py'),
            '--pcap', *[str(x) for x in t4_spec['pcaps']],
            '--out', str(ev_t4), *common_flags,
        ], stdout=subprocess.DEVNULL)
        m_t4 = _score_csv(ev_t4 / 'predictions.csv', t4_spec['y_true'], t4_spec['pkt_tids'], t4_spec['attack_table'])
        s_t4 = json.loads((ev_t4 / 'summary.json').read_text(encoding='utf-8'))
        m_t4['ee_engine_rate'] = float((s_t4['v8_exit1_packets'] + s_t4['v8_exit2_packets']) / max(1, s_t4['packets_emitted']))
        m_t4['reference_updates'] = int(s_t4.get('reference_updates', 0))

        ev_13 = sd_dir / 'eval_exp13'
        subprocess.check_call([
            sys.executable, str(pkg_root / 'run_v8_edge.py'),
            '--pcap', *[str(x) for x in e13_spec['pcaps']],
            '--out', str(ev_13), *common_flags,
        ], stdout=subprocess.DEVNULL)
        m_13 = _score_csv(ev_13 / 'predictions.csv', e13_spec['y_true'], e13_spec['pkt_tids'], e13_spec['attack_table'])
        s_13 = json.loads((ev_13 / 'summary.json').read_text(encoding='utf-8'))
        m_13['ee_engine_rate'] = float((s_13['v8_exit1_packets'] + s_13['v8_exit2_packets']) / max(1, s_13['packets_emitted']))
        m_13['reference_updates'] = int(s_13.get('reference_updates', 0))

        rec = {
            'seed': int(seed),
            'wall_seconds': round(time.perf_counter() - st0, 2),
            'base_ganvae': {
                'best_epoch': base_meta['best_epoch'],
                'epochs_run': base_meta['epochs_run'],
                'best_val_mse': base_meta['best_val_mse'],
                'threshold': base_meta['threshold'],
                'divisors': base_meta['divisors'],
                'model_sha256': base_meta['model_sha256'],
            },
            'refit_groups': {'diversity': n_div, 'quality_exit': n_qe},
            't3_calibration': t3_meta,
            't4_blind_8h': m_t4,
            'exp_1_3': m_13,
        }
        print(
            f'  [SEED {seed} DONE] t4 F1={m_t4["f1"]*100:.3f}% FPR={m_t4["fpr"]*100:.3f}% MCC={m_t4["mcc"]:.4f} | '
            f'exp13 F1={m_13["f1"]*100:.3f}% FPR={m_13["fpr"]*100:.3f}% MCC={m_13["mcc"]:.4f} ({rec["wall_seconds"]:.1f}s)',
            flush=True,
        )
        if not args.keep_artifacts:
            shutil.rmtree(sd_dir, ignore_errors=True)
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        per_seed = list(ex.map(_run_one_seed, args.seeds))
    per_seed.sort(key=lambda r: r['seed'])

    agg = {}
    for ds in ('t4_blind_8h', 'exp_1_3'):
        agg[ds] = {
            k: _agg([r[ds][k] for r in per_seed])
            for k in ('f1', 'fpr', 'recall', 'precision', 'mcc', 'balanced_accuracy', 'macro_recall_by_attack', 'ee_engine_rate')
        }
    agg['base_ganvae'] = {
        'best_val_mse': _agg([r['base_ganvae']['best_val_mse'] for r in per_seed]),
        'threshold': _agg([r['base_ganvae']['threshold'] for r in per_seed]),
    }

    report = {
        'schema': 'multiseed_e2e_v853_v2_zero_overlap',
        'created_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'total_wall_seconds': round(time.perf_counter() - t_all, 2),
        'hardware_host': f'{platform.node()} ({platform.processor()})',
        'seeds': [int(s) for s in args.seeds],
        'epochs_max': int(args.epochs),
        'patience': int(args.patience),
        'train_benign_packets': 50000,
        'benign_refit_packets': int(len(X_ben_raw)),
        'refit_source': 'train_benign_edge_only',
        'refit_pcaps': refit_pcap_names,
        'dev_pcaps': list(DEV_PCAP_NAMES),
        'refit_vs_dev_packet_overlap': int(overlap_audit['exact_ts_and_bytes_overlap']),
        'overlap_audit': overlap_audit,
        't3_calibration_mode': 'clean_6split_delta_0_025_per_exit',
        'evaluation_profile': 'V8.5.3 FP32 (canonical run_v8_edge.py, 512/10s, --conformal-eefp --adaptive-behavior --at-v2 --continuous-stream)',
        'note': (
            'Production checkpoint (seed=104) was trained on full external DNN_EDGE_PCAP (~1.2 GB). '
            'These 3 independent seeds train end-to-end from the portable 50,000-packet benign Edge slice set '
            '(cap 100 epochs, early stopping patience=10; Diversity/Quality refit strictly on the same 50,000 '
            'train_benign_edge packets with 0 overlap against the 140,000-packet dev_unlabeled T3 6-split pool).'
        ),
        'per_seed': per_seed,
        'aggregate': agg,
    }
    (out / 'MULTISEED_E2E_V853.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out / 'MULTISEED_E2E_V853.md').write_text(_render_md(report), encoding='utf-8')
    print(f'[MULTISEED DONE] Wrote {out / "MULTISEED_E2E_V853.json"} ({report["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
