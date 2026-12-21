# -*- coding: utf-8 -*-
"""T3 Training & Statistical Calibration: Label-Free Split-Conformal + Learn-then-Test EEFP.

STRICT ZERO-ATTACK-LABEL CONTRACT:
  - Never loads, reads, stores, or references ground-truth attack label files.
  - Meta-classifier targets are strictly consistency with the full Exit-3 pipeline:
        target_1 = I[y1_conf == y3],   target_2 = I[y2_conf == y3].
  - Split-conformal p-values (p(x) = (1 + #{s_cal >= s(x)}) / (n + 1)) are calibrated
    exclusively on held-out nominal benign calibration slices (`role == 'benign_cal'`).
  - Uncertainty-band two-threshold gating (tau_low, tau_high) is calibrated on a
    disjoint calibration split via Learn-then-Test (LTT) with exact Binomial bounds
    and Bonferroni FWER control across the threshold grid.
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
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


# Packet-disjoint development streams (0% overlap with test captures; 0 GothX packets).
# `benign_cal` streams are source/nominal benign captures used exclusively for split-conformal p-values.
_DEV_DIR = EDGE_ROOT.parent / 'datasets' / 'dev_unlabeled'
DEFAULT_DEV_STREAMS = [
    (_DEV_DIR / 'ids2020_normal_0_30k.pcap', 'benign_cal', 0, 30000, 'ids2020_normal_0_30k'),
    (_DEV_DIR / 'edge_modbus_60k_75k.pcap', 'benign_cal', 0, 15000, 'edge_modbus_60k_75k'),
    (_DEV_DIR / 'edge_temp_60k_75k.pcap', 'benign_cal', 0, 15000, 'edge_temp_60k_75k'),
    (_DEV_DIR / 'mqttset_benign_120k_140k.pcap', 'benign_cal', 0, 20000, 'mqttset_benign_120k_140k'),
    (_DEV_DIR / 'mqttset_malaria_60k_80k.pcap', 'unlabeled_stream', 0, 20000, 'mqttset_stream_60k_80k'),
    (_DEV_DIR / 'ids2020_bruteforce_0_15k.pcap', 'unlabeled_stream', 0, 15000, 'ids2020_stream_0_15k'),
    (_DEV_DIR / 'edge_syn_60k_70k.pcap', 'unlabeled_stream', 0, 10000, 'edge_stream_syn_60k_70k'),
    (_DEV_DIR / 'edge_udp_60k_68k.pcap', 'unlabeled_stream', 0, 8000, 'edge_stream_udp_60k_68k'),
    (_DEV_DIR / 'edge_http_60k_67k.pcap', 'unlabeled_stream', 0, 7000, 'edge_stream_http_60k_67k'),
]


class EEFlattenMLP(nn.Module):
    """Lightweight 2-layer MLP consistency predictor (runtime-compatible with V8.1 ONNX)."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, depth: int = 2):
        super().__init__()
        layers = []
        for i in range(depth):
            in_f = in_dim if i == 0 else hidden_dim
            out_f = 1 if i == depth - 1 else hidden_dim
            layers.append(nn.Linear(in_f, out_f))
            if i < depth - 1:
                layers.append(nn.ReLU())
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(-1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def collect_unlabeled_dev_dataset(specs, cache_path: Path, force_recollect: bool = False):
    if cache_path.is_file() and not force_recollect:
        print(f'[T3] Loading cached unlabeled 3-exit dev traces from {cache_path}', flush=True)
        return dict(np.load(cache_path, allow_pickle=False))

    os.environ['V8_PRECISION'] = 'fp32'
    os.environ['V8_ORT_THREADS'] = '1'
    engine = EarlyDiverseIDS(adaptation=True, eefp_enabled=False, seed=20261102)
    engine.preserve_unverified_source_alerts = True
    engine.early_exit = True
    engine.collect_eefp_records = True
    engine.adaptive_behavior = True

    stream = SessionBuffer(
        engine,
        max_wait_seconds=30.0,
        session_mode='guard',
        early_session_alerts=True,
        early_probe_policy='event',
        adaptive_behavior=True,
    )

    cols = {k: [] for k in [
        'X', 'X2', 'y1', 'y2', 'y3', 'score1', 'score2',
        'exit3_rescuable', 'own_risk', 'definite_attack', 'definite_normal',
        'core_allowed', 'media_eligible', 'normal_ok', 'is_benign_cal',
        'win_in_stream', 'split_tag',
    ]}
    # split_tag: 0 = MLP train (0..60%), 1 = benign split-conformal s_cal (60..80%), 2 = LTT & held-out verification (80..100%)
    next_id = 0
    clock_base = 0.0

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
                stream.push_packet(packet, link, next_id, clock, meta)
                next_id += 1
                local += 1
                seen += 1
        stream.finish_input()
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
            f'[T3] Collected {name} ({stream_role}): {n_rows} pkts in {dt:.1f}s | '
            f'agree(y1,y3)={(y1_f == y3_f).mean():.4f} agree(y2,y3)={(y2_f == y3_f).mean():.4f}',
            flush=True,
        )

    data = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **data)
    print(f'[T3] Saved unlabeled 3-exit dataset ({len(data["X"])} rows) -> {cache_path}', flush=True)
    return data


def train_consistency_mlp(X_tr, tgt_tr, X_va, tgt_va, hidden_dim=32, depth=2, lr=1e-3, epochs=60, seed=20261102):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EEFlattenMLP(in_dim=X_tr.shape[1], hidden_dim=hidden_dim, depth=depth)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction='mean')

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(tgt_tr)
    X_va_t = torch.from_numpy(X_va)
    y_va_t = torch.from_numpy(tgt_va)

    best_loss = float('inf')
    best_state = None
    stale = 0
    batch_size = 512

    for _ep in range(epochs):
        model.train()
        order = rng.permutation(len(X_tr))
        for i in range(0, len(order), batch_size):
            ix = order[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = bce(model(X_tr_t[ix]), y_tr_t[ix])
            loss.backward()
            opt.step()

        model.eval()
        with torch.inference_mode():
            val_loss = float(bce(model(X_va_t), y_va_t).item())
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 10:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_loss


def export_fp32_and_q8_0(module: nn.Module, in_dim: int, name: str):
    fp32_path = EDGE_ROOT / 'runtime' / 'models' / 'fp32' / f'{name}.onnx'
    q8_path = EDGE_ROOT / 'runtime' / 'models' / 'int8_ptq_mixed' / f'{name}.onnx'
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
    return fp32_path, fp32_path.stat().st_size, q8_path, q8_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--force-recollect', action='store_true')
    p.add_argument('--hidden-dim', type=int, default=32)
    p.add_argument('--alpha', type=float, default=0.01, help='Default target benign FPR for split-conformal p-value')
    p.add_argument('--epsilon', type=float, default=0.01, help='Default LTT disagreement bound epsilon')
    p.add_argument('--delta', type=float, default=0.05, help='Statistical confidence 1 - delta')
    p.add_argument('--eta', type=float, default=0.10, help='Finite-population Serfling-Hoeffding tolerance eta')
    p.add_argument('--seed', type=int, default=20261217)
    args = p.parse_args()

    cache_path = EDGE_ROOT / 'outputs' / 'conformal_eefp' / 'dev_unlabeled_3exit.npz'
    data = collect_unlabeled_dev_dataset(DEFAULT_DEV_STREAMS, cache_path, force_recollect=args.force_recollect)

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
    split_tag = data['split_tag'].astype(np.uint8)

    tr = (split_tag == 0)
    conf_cal = (split_tag == 1) & is_benign_cal
    ltt_val = (split_tag == 2)
    benign_holdout = ltt_val & is_benign_cal

    # Exclude definite anomalies and source-level OOD outliers so s_cal matches nominal tau=1.0517 domain
    nom_cal_1 = conf_cal & (~def_atk) & (~y1)
    nom_cal_2 = conf_cal & (~def_atk) & (~y2)
    s_cal_1 = np.sort(s1[nom_cal_1]).astype(np.float64)
    s_cal_2 = np.sort(s2[nom_cal_2]).astype(np.float64)

    # Conformal p-values for statistical confirmation gating (zero attack labels!)
    pval_1_all = conformal_pvalues(s1, s_cal_1)
    pval_2_all = conformal_pvalues(s2, s_cal_2)

    # Check empirical benign FPR across target alpha levels on disjoint nominal benign_holdout
    alpha_grid = [0.005, 0.01, 0.02, 0.05, 0.10]
    ben_nom_1 = benign_holdout & (~def_atk) & (~y1)
    ben_nom_2 = benign_holdout & (~def_atk) & (~y2)
    benign_pval_1 = conformal_pvalues(s1[ben_nom_1], s_cal_1)
    benign_pval_2 = conformal_pvalues(s2[ben_nom_2], s_cal_2)
    alpha_audit = []
    for alp in alpha_grid:
        alpha_audit.append(dict(
            alpha=alp,
            n_benign_holdout_exit1=int(ben_nom_1.sum()),
            n_benign_holdout_exit2=int(ben_nom_2.sum()),
            exit1_nominal_fpr=float((benign_pval_1 <= alp).mean()),
            exit2_nominal_fpr=float((benign_pval_2 <= alp).mean()),
        ))

    # Pure consistency targets: agree with full Exit-3 decision (NO y_true!)
    t1_cons = (y1 == y3).astype(np.float32)
    t2_cons = (y2 == y3).astype(np.float32)

    center_1 = X[tr].mean(axis=0).astype(np.float32)
    scale_1 = np.maximum(X[tr].std(axis=0), 1e-3).astype(np.float32)
    X1_tr = np.clip((X[tr] - center_1) / scale_1, -20.0, 20.0)
    X1_va = np.clip((X[ltt_val] - center_1) / scale_1, -20.0, 20.0)

    center_2 = X_hist[tr].mean(axis=0).astype(np.float32)
    scale_2 = np.maximum(X_hist[tr].std(axis=0), 1e-3).astype(np.float32)
    X2_tr = np.clip((X_hist[tr] - center_2) / scale_2, -20.0, 20.0)
    X2_va = np.clip((X_hist[ltt_val] - center_2) / scale_2, -20.0, 20.0)

    mlp_1, loss_1 = train_consistency_mlp(
        X1_tr, t1_cons[tr], X1_va, t1_cons[ltt_val],
        hidden_dim=args.hidden_dim, depth=2, lr=1e-3, epochs=60, seed=args.seed,
    )
    mlp_2, loss_2 = train_consistency_mlp(
        X2_tr, t2_cons[tr], X2_va, t2_cons[ltt_val],
        hidden_dim=args.hidden_dim, depth=2, lr=1e-3, epochs=60, seed=args.seed + 1,
    )

    with torch.inference_mode():
        p1_va = _sigmoid(mlp_1(torch.from_numpy(X1_va)).numpy())
        p2_va = _sigmoid(mlp_2(torch.from_numpy(X2_va)).numpy())

    # Map consistency probability + tentative decision to monotone [0, 1] uncertainty score u
    alp_def = float(args.alpha)
    u1_va = consistency_to_uncertainty_score(y1[ltt_val], p1_va)
    u2_va = consistency_to_uncertainty_score(y2[ltt_val], p2_va)

    epsilons = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    pv1_va = pval_1_all[ltt_val]
    pv2_va = pval_2_all[ltt_val]
    allow_n1 = (~y1[ltt_val]) & (~def_atk[ltt_val]) & ((pv1_va > alp_def) | def_norm[ltt_val])
    at_rescuable_va = (core_ok[ltt_val] | media_el[ltt_val]) & (~def_atk[ltt_val])
    allow_a1 = y1[ltt_val] & (~at_rescuable_va) & ((pv1_va <= alp_def) | def_atk[ltt_val])
    ltt_1 = ltt_calibrate_two_thresholds(u1_va, y3[ltt_val], allow_n1, allow_a1, epsilons, delta=args.delta)

    # Calibrate Exit 2 on packets NOT exited at Exit 1 (under default epsilon) so it matches runtime cascade
    def_ltt1 = ltt_1[f'{args.epsilon:.4g}']
    ex1_default = (allow_n1 & (u1_va <= def_ltt1['tau_low'])) | (allow_a1 & (u1_va >= def_ltt1['tau_high']))
    unres_va = ~ex1_default if (~ex1_default).sum() >= 200 else np.ones(len(u1_va), dtype=bool)
    allow_n2 = (~y2[ltt_val][unres_va]) & (~def_atk[ltt_val][unres_va]) & (~own_risk[ltt_val][unres_va]) & ((pv2_va[unres_va] > alp_def) | normal_ok[ltt_val][unres_va])
    allow_a2 = y2[ltt_val][unres_va] & (~ex3_res[ltt_val][unres_va]) & ((pv2_va[unres_va] <= alp_def) | def_atk[ltt_val][unres_va])
    ltt_2 = ltt_calibrate_two_thresholds(u2_va[unres_va], y3[ltt_val][unres_va], allow_n2, allow_a2, epsilons, delta=args.delta)

    # Export FP32 & Q8_0 (W8A32) ONNX models
    fp32_1, fp32_1_b, q8_1, q8_1_b = export_fp32_and_q8_0(mlp_1, X.shape[1], 'eefp_exit1_conformal')
    fp32_2, fp32_2_b, q8_2, q8_2_b = export_fp32_and_q8_0(mlp_2, X_hist.shape[1], 'eefp_exit2_conformal')

    artifact = dict(
        version='T3-Conformal-LTT-EEFP-20261217',
        attack_labels_used=False,
        target_definition='consistency_with_full_exit3_y1==y3_y2==y3',
        default_alpha=float(args.alpha),
        default_epsilon=float(args.epsilon),
        delta=float(args.delta),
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
        reserved_window_256=statistical_reserved_count(256, args.eta, args.delta),
        dev_streams=[dict(path=str(s[0]), role=s[1], skip=s[2], limit=s[3], name=s[4]) for s in DEFAULT_DEV_STREAMS],
    )
    out_pkl = EDGE_ROOT / 'runtime' / 'artifacts' / 'eefp_conformal.pkl'
    save_portable(artifact, out_pkl)

    report = dict(
        version=artifact['version'],
        attack_labels_used=False,
        counts=dict(
            total_dev_rows=int(len(X)),
            train_rows=int(tr.sum()),
            benign_conformal_cal_rows_exit1=int(nom_cal_1.sum()),
            benign_conformal_cal_rows_exit2=int(nom_cal_2.sum()),
            ltt_validation_rows=int(ltt_val.sum()),
            benign_holdout_rows=int(benign_holdout.sum()),
            exit2_unresolved_ltt_rows=int(unres_va.sum()),
        ),
        consistency_baseline_rates=dict(
            train_exit1_agree_rate=float(t1_cons[tr].mean()),
            val_exit1_agree_rate=float(t1_cons[ltt_val].mean()),
            train_exit2_agree_rate=float(t2_cons[tr].mean()),
            val_exit2_agree_rate=float(t2_cons[ltt_val].mean()),
            val_bce_loss_exit1=loss_1,
            val_bce_loss_exit2=loss_2,
        ),
        statistical_reserved_samples=dict(
            eta=float(args.eta),
            delta=float(args.delta),
            window_1000=statistical_reserved_count(1000, args.eta, args.delta),
            window_512=statistical_reserved_count(512, args.eta, args.delta),
            window_256=statistical_reserved_count(256, args.eta, args.delta),
        ),
        split_conformal_benign_audit=alpha_audit,
        ltt_exit1=ltt_1,
        ltt_exit2=ltt_2,
        onnx_sizes_bytes=dict(
            eefp_exit1_conformal_fp32=fp32_1_b,
            eefp_exit1_conformal_q8_0=q8_1_b,
            eefp_exit2_conformal_fp32=fp32_2_b,
            eefp_exit2_conformal_q8_0=q8_2_b,
        ),
        artifact_path=str(out_pkl),
        artifact_sha256=sha256_file(out_pkl),
    )
    out_report = EDGE_ROOT / 'CONFORMAL_EEFP_CALIBRATION_REPORT.json'
    out_report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'[T3 CALIBRATION DONE] Saved {out_pkl} and {out_report}', flush=True)
    print(json.dumps({k: v for k, v in report.items()}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
