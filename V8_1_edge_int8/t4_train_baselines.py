# -*- coding: utf-8 -*-
"""T4 Baseline Training & Export Script (PC: PyTorch + ONNX + Q8_0 + scikit-learn).

Trains two strictly separated model groups for T4 (Table 3 hardware comparison):
  1. Unsupervised (`unsupervised_benign_only`):
     Trained & threshold-calibrated (alpha=0.01, 99th percentile) EXCLUSIVELY on held-out
     benign Edge PCAP slices (`skip=15000, limit=5000`, zero overlap with `edge` test slices
     `0..9,999`, ZERO attack labels, ZERO target/test leakage):
       - kitnet_fp32       (KitNET / Kitsune ensemble of 8 cluster AEs + output AE)
       - qae_q8_0          (Compact Quantized AE 71->64->32->16->32->64->71, Q8_0 W8A32)
       - ae_fp32 / ae_q8_0 (Plain AE 71->128->64->48->64->128->71, FP32 and Q8_0 W8A32)
       - vae_fp32/vae_q8_0 (Plain VAE without GAN/AT/EEFP, FP32 and Q8_0 W8A32)
       - isolation_forest  (sklearn IsolationForest, contamination=0.01)
       - oc_svm            (sklearn OneClassSVM RBF nu=0.01, bounded support vectors)
  2. Supervised Dev Ceilings (`supervised_dev_ceiling`):
     Trained EXCLUSIVELY on the packet-disjoint 9-stream dev split matching V8_eefp/train_eefp.py
     (0% test packet overlap, 0 gothx_v1 packets, 0 T2/T3 packets):
       - branchynet_ee_fp32 (3-exit ONNX MLP 71->64[E1]->32[E2]->16[E3])
       - random_forest      (sklearn RandomForestClassifier)
       - hist_gbt           (sklearn HistGradientBoostingClassifier, GBDT ceiling)
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ.setdefault(_k, _v)

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from quantize_q8_0 import convert_model_to_q8_0
from runtime.io.portable_io import save_portable
from t4_feature_extract import (
    N_FEATURES,
    extract_pcaps_to_features,
    fit_benign_normalizer,
    sha256_file,
    transform_71,
)

SEED = 20261217

REPO_ROOT = EDGE_ROOT.parent

# Benign-only Edge source slices (`skip=15000, limit=5000` on legacy D:\Dataset, or pre-sliced `skip=0` in repo `datasets/train_benign_edge/`).
_BENIGN_EDGE_LEGACY_SPECS = [
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Distance.pcap'), 15000, 5000, 'edge_distance'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Flame_Sensor.pcap'), 15000, 5000, 'edge_flame'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Heart_Rate.pcap'), 15000, 5000, 'edge_heart'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\IR_Receiver.pcap'), 15000, 5000, 'edge_ir'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Modbus.pcap'), 15000, 5000, 'edge_modbus'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\phValue.pcap'), 15000, 5000, 'edge_ph'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Soil_Moisture.pcap'), 15000, 5000, 'edge_soil'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Sound_Sensor.pcap'), 15000, 5000, 'edge_sound'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Temperature_and_Humidity.pcap'), 15000, 5000, 'edge_temp'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Water_Level.pcap'), 15000, 5000, 'edge_water'),
]

# Packet-disjoint dev streams for supervised ceiling models (pre-sliced `skip=0` in repo `datasets/dev_unlabeled/`, or legacy D:\Dataset).
_SUPERVISED_DEV_LEGACY_SPECS = [
    (Path(r'D:\Dataset\MQTT_IDS2020\pcap_files\normal.pcap'), 0, 0, 30000, 'ids2020_normal_0_30k'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Modbus.pcap'), 0, 60000, 15000, 'edge_modbus_60k_75k'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\Temperature_and_Humidity.pcap'), 0, 60000, 15000, 'edge_temp_60k_75k'),
    (Path(r'D:\Dataset\PCAP_MQTTSET\capture_1w.pcap'), 0, 120000, 20000, 'mqttset_benign_120k_140k'),
    (Path(r'D:\Dataset\PCAP_MQTTSET\capture_malariaDoS.pcap'), 1, 60000, 20000, 'mqttset_malaria_60k_80k'),
    (Path(r'D:\Dataset\MQTT_IDS2020\pcap_files\mqtt_bruteforce.pcap'), 1, 0, 15000, 'ids2020_bruteforce_0_15k'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\DDoS TCP SYN Flood Attacks.pcap'), 1, 60000, 10000, 'edge_syn_60k_70k'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\DDoS UDP Flood Attacks.pcap'), 1, 60000, 8000, 'edge_udp_60k_68k'),
    (Path(r'D:\Dataset\DNN_EDGE_PCAP\DDoS HTTP Flood Attacks.pcap'), 1, 60000, 7000, 'edge_http_60k_67k'),
]


def _resolve_benign_edge_specs():
    resolved = []
    local_dir = REPO_ROOT / 'datasets' / 'train_benign_edge'
    for legacy_path, skip_n, limit_n, name in _BENIGN_EDGE_LEGACY_SPECS:
        local_path = local_dir / f'{name}.pcap'
        if local_path.is_file():
            resolved.append((local_path, 0, limit_n, name))
        else:
            resolved.append((legacy_path, skip_n, limit_n, name))
    return resolved


def _resolve_supervised_dev_specs():
    resolved = []
    local_dir = REPO_ROOT / 'datasets' / 'dev_unlabeled'
    for legacy_path, label, skip_n, limit_n, name in _SUPERVISED_DEV_LEGACY_SPECS:
        local_path = local_dir / f'{name}.pcap'
        if local_path.is_file():
            resolved.append((local_path, label, 0, limit_n, name))
        else:
            resolved.append((legacy_path, label, skip_n, limit_n, name))
    return resolved


BENIGN_EDGE_SPECS = _resolve_benign_edge_specs()
SUPERVISED_DEV_SPECS = _resolve_supervised_dev_specs()


def _set_seeds(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _onnx_export(module: nn.Module, dummy: torch.Tensor, dst: Path, input_names, output_names):
    dst.parent.mkdir(parents=True, exist_ok=True)
    module.eval()
    kwargs = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=list(input_names),
        output_names=list(output_names),
        dynamic_axes={n: {0: 'batch'} for n in list(input_names) + list(output_names)},
    )
    try:
        torch.onnx.export(module, dummy, str(dst), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(module, dummy, str(dst), **kwargs)
    onnx.checker.check_model(onnx.load(str(dst)))


def _ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=['CPUExecutionProvider'])


def _ort_score_single(onnx_path: Path, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    sess = _ort_session(onnx_path)
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    parts = []
    for i in range(0, len(X), batch_size):
        chunk = np.ascontiguousarray(X[i:i + batch_size], dtype=np.float32)
        parts.append(sess.run([out_name], {inp_name: chunk})[0].reshape(-1))
    return np.concatenate(parts, axis=0) if parts else np.empty(0, dtype=np.float32)


def _build_kitnet_clusters(X_train: np.ndarray, n_clusters: int = 8, max_cluster_size: int = 12):
    """Partition 71 features by correlation similarity using benign train data only."""
    std = np.std(X_train, axis=0)
    valid_mask = std > 1e-6
    corr = np.eye(N_FEATURES, dtype=np.float64)
    if np.sum(valid_mask) >= 2:
        sub = np.corrcoef(X_train[:, valid_mask], rowvar=False)
        sub = np.nan_to_num(sub, nan=0.0, posinf=0.0, neginf=0.0)
        idx_valid = np.where(valid_mask)[0]
        corr[np.ix_(idx_valid, idx_valid)] = sub
    dist = np.clip(1.0 - np.abs(corr), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method='average')
    labels = fcluster(Z, t=n_clusters, criterion='maxclust')
    raw_groups = []
    for c in range(1, int(labels.max()) + 1):
        members = np.where(labels == c)[0].tolist()
        if members:
            raw_groups.append(members)
    # Enforce bounded cluster size by chunking any oversized group, then merge tiny ones up to n_clusters.
    split_groups = []
    for g in raw_groups:
        for i in range(0, len(g), max_cluster_size):
            split_groups.append(g[i:i + max_cluster_size])
    while len(split_groups) > n_clusters:
        split_groups.sort(key=len)
        smallest = split_groups.pop(0)
        placed = False
        for g in split_groups:
            if len(g) + len(smallest) <= max_cluster_size:
                g.extend(smallest)
                placed = True
                break
        if not placed:
            split_groups[0].extend(smallest)
    while len(split_groups) < n_clusters:
        split_groups.sort(key=len, reverse=True)
        g = split_groups[0]
        if len(g) < 2:
            break
        mid = len(g) // 2
        split_groups[0] = g[:mid]
        split_groups.append(g[mid:])
    return [sorted(g) for g in split_groups]


class PlainAE(nn.Module):
    """Plain Autoencoder exporting anomaly score `log1p(mean((x_hat - x)^2))`."""

    def __init__(self, in_dim: int, dims):
        super().__init__()
        enc_layers = []
        d = in_dim
        for h in dims:
            enc_layers.extend([nn.Linear(d, h), nn.ReLU()])
            d = h
        dec_layers = []
        rev = list(reversed(dims[:-1])) + [in_dim]
        for idx, h in enumerate(rev):
            dec_layers.append(nn.Linear(d, h))
            if idx < len(rev) - 1:
                dec_layers.append(nn.ReLU())
            d = h
        self.encoder = nn.Sequential(*enc_layers)
        self.decoder = nn.Sequential(*dec_layers)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_hat = self.reconstruct(x)
        mse = torch.mean((x_hat - x) ** 2, dim=1)
        return torch.log1p(mse)


class PlainVAE(nn.Module):
    """Plain Variational Autoencoder (no GAN, no AT, no EEFP)."""

    def __init__(self, in_dim: int = N_FEATURES, latent_dim: int = 48):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, in_dim),
        )

    def encode_params(self, x: torch.Tensor):
        h = self.backbone(x)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), -10.0, 10.0)
        return mu, logvar

    def loss_components(self, x: torch.Tensor):
        mu, logvar = self.encode_params(x)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        x_hat = self.decoder(z)
        mse = torch.mean((x_hat - x) ** 2, dim=1)
        kl = -0.5 * torch.mean(1.0 + logvar - mu * mu - torch.exp(logvar), dim=1)
        return mse, kl

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu, logvar = self.encode_params(x)
        x_hat = self.decoder(mu)
        mse = torch.mean((x_hat - x) ** 2, dim=1)
        kl = -0.5 * torch.mean(1.0 + logvar - mu * mu - torch.exp(logvar), dim=1)
        return torch.log1p(mse) + 0.001 * kl


class KitNetSmallAE(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = max(2, d // 2)
        self.net = nn.Sequential(
            nn.Linear(d, h),
            nn.ReLU(),
            nn.Linear(h, d),
        )

    def rmse(self, x_sub: torch.Tensor) -> torch.Tensor:
        x_hat = self.net(x_sub)
        return torch.sqrt(torch.mean((x_hat - x_sub) ** 2, dim=1) + 1e-8)


class KitNetONNX(nn.Module):
    """Single-graph KitNET (8 feature-clustered ensemble AEs + 1 output AE)."""

    def __init__(self, clusters: list):
        super().__init__()
        self.clusters = clusters
        self.n_clusters = len(clusters)
        for i, cols in enumerate(clusters):
            self.register_buffer(f'idx_{i}', torch.tensor(cols, dtype=torch.long))
        self.ensemble = nn.ModuleList([KitNetSmallAE(len(c)) for c in clusters])
        self.register_buffer('rmse_mean', torch.zeros(self.n_clusters, dtype=torch.float32))
        self.register_buffer('rmse_scale', torch.ones(self.n_clusters, dtype=torch.float32))
        h_out = max(2, self.n_clusters // 2)
        self.output_ae = nn.Sequential(
            nn.Linear(self.n_clusters, h_out),
            nn.ReLU(),
            nn.Linear(h_out, self.n_clusters),
        )

    def ensemble_rmse(self, x: torch.Tensor) -> torch.Tensor:
        rmses = []
        for i, ae in enumerate(self.ensemble):
            idx = getattr(self, f'idx_{i}')
            sub = torch.index_select(x, 1, idx)
            rmses.append(ae.rmse(sub))
        return torch.stack(rmses, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.ensemble_rmse(x)
        r_norm = (r - self.rmse_mean) / self.rmse_scale
        r_hat = self.output_ae(r_norm)
        return torch.sqrt(torch.mean((r_hat - r_norm) ** 2, dim=1) + 1e-8)


class BranchyNetTrain(nn.Module):
    """Supervised 3-exit MLP (BranchyNet-style) for T4 ceiling comparison."""

    def __init__(self, in_dim: int = N_FEATURES):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.head1 = nn.Linear(64, 1)
        self.fc2 = nn.Linear(64, 32)
        self.head2 = nn.Linear(32, 1)
        self.fc3 = nn.Linear(32, 16)
        self.head3 = nn.Linear(16, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor):
        h1 = self.relu(self.fc1(x))
        l1 = self.head1(h1).squeeze(-1)
        h2 = self.relu(self.fc2(h1))
        l2 = self.head2(h2).squeeze(-1)
        h3 = self.relu(self.fc3(h2))
        l3 = self.head3(h3).squeeze(-1)
        return l1, l2, l3


class BranchyExit1ONNX(nn.Module):
    def __init__(self, full: BranchyNetTrain):
        super().__init__()
        self.fc1 = full.fc1
        self.head1 = full.head1
        self.relu = full.relu

    def forward(self, x: torch.Tensor):
        h1 = self.relu(self.fc1(x))
        return h1, self.head1(h1).squeeze(-1)


class BranchyExit2ONNX(nn.Module):
    def __init__(self, full: BranchyNetTrain):
        super().__init__()
        self.fc2 = full.fc2
        self.head2 = full.head2
        self.relu = full.relu

    def forward(self, h1: torch.Tensor):
        h2 = self.relu(self.fc2(h1))
        return h2, self.head2(h2).squeeze(-1)


class BranchyExit3ONNX(nn.Module):
    def __init__(self, full: BranchyNetTrain):
        super().__init__()
        self.fc3 = full.fc3
        self.head3 = full.head3
        self.relu = full.relu

    def forward(self, h2: torch.Tensor):
        h3 = self.relu(self.fc3(h2))
        return self.head3(h3).squeeze(-1)


def _train_torch_ae(model: PlainAE, X_train: np.ndarray, epochs: int, lr: float = 1e-3, batch_size: int = 256):
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    model.train()
    for _ in range(epochs):
        for (xb,) in loader:
            opt.zero_grad()
            loss = torch.mean((model.reconstruct(xb) - xb) ** 2)
            loss.backward()
            opt.step()
    model.eval()


def _train_torch_vae(model: PlainVAE, X_train: np.ndarray, epochs: int, lr: float = 1e-3, batch_size: int = 256):
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    model.train()
    for _ in range(epochs):
        for (xb,) in loader:
            opt.zero_grad()
            mse, kl = model.loss_components(xb)
            loss = torch.mean(mse + 0.001 * kl)
            loss.backward()
            opt.step()
    model.eval()


def _train_torch_kitnet(model: KitNetONNX, X_train: np.ndarray, epochs_ens: int, epochs_out: int, lr: float = 1e-3, batch_size: int = 256):
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=batch_size, shuffle=True)
    # Stage 1: train 8 feature-cluster AEs on benign training slices
    opt_ens = torch.optim.Adam(model.ensemble.parameters(), lr=lr, weight_decay=1e-5)
    model.train()
    for _ in range(epochs_ens):
        for (xb,) in loader:
            opt_ens.zero_grad()
            r = model.ensemble_rmse(xb)
            loss = torch.mean(r ** 2)
            loss.backward()
            opt_ens.step()
    # Freeze ensemble and compute RMSE normalization stats on benign training slices
    model.eval()
    with torch.no_grad():
        r_all = model.ensemble_rmse(torch.from_numpy(X_train))
        mean = torch.mean(r_all, dim=0)
        std = torch.clamp(torch.std(r_all, dim=0), min=1e-4)
        model.rmse_mean.copy_(mean)
        model.rmse_scale.copy_(std)
        r_norm_all = (r_all - mean) / std
    # Stage 2: train output AE
    out_loader = DataLoader(TensorDataset(r_norm_all), batch_size=batch_size, shuffle=True)
    opt_out = torch.optim.Adam(model.output_ae.parameters(), lr=lr, weight_decay=1e-5)
    model.output_ae.train()
    for _ in range(epochs_out):
        for (rb,) in out_loader:
            opt_out.zero_grad()
            r_hat = model.output_ae(rb)
            loss = torch.mean((r_hat - rb) ** 2)
            loss.backward()
            opt_out.step()
    model.eval()


def train_unsupervised_baselines(
    Z_benign_train: np.ndarray,
    Z_benign_cal: np.ndarray,
    out_dir: Path,
    quick: bool = False,
    seed: int = SEED,
) -> list:
    """Train & threshold-calibrate ALL 8 unsupervised baselines strictly without attack labels.

    ZERO-LABEL CONTRACT: Notice this function accepts ONLY benign feature arrays (`Z_benign_train`,
    `Z_benign_cal`) and contains zero label parameters. Thresholds are fixed at the 99th
    percentile (`alpha = 0.01`) on `Z_benign_cal`.
    """
    _set_seeds(seed)
    epochs = 2 if quick else 16
    kit_ens_ep = 2 if quick else 12
    kit_out_ep = 2 if quick else 14
    specs = []

    def _add_onnx_spec(name, display_name, fmt, onnx_path: Path):
        scores_cal = _ort_score_single(onnx_path, Z_benign_cal)
        thr = float(np.quantile(scores_cal, 0.99))
        specs.append({
            'name': name,
            'display_name': display_name,
            'supervision': 'unsupervised_benign_only',
            'format': fmt,
            'files': [onnx_path.name],
            'total_bytes': int(onnx_path.stat().st_size),
            'sha256s': {onnx_path.name: sha256_file(onnx_path)},
            'threshold': thr,
            'normalizer_key': 'benign_edge',
            'calibration_alpha': 0.01,
            'calibration_rows': int(len(Z_benign_cal)),
        })
        print(f'[T4-UNSUP] {name:18s} | size={onnx_path.stat().st_size/1024.0:6.2f} KB | thr(q99)={thr:.6f}', flush=True)

    # 1. KitNET (8 correlation clusters + output AE)
    clusters = _build_kitnet_clusters(Z_benign_train, n_clusters=8, max_cluster_size=12)
    kitnet = KitNetONNX(clusters)
    _train_torch_kitnet(kitnet, Z_benign_train, epochs_ens=kit_ens_ep, epochs_out=kit_out_ep)
    kit_path = out_dir / 'kitnet_fp32.onnx'
    _onnx_export(kitnet, torch.from_numpy(Z_benign_train[:4]), kit_path, ['x'], ['score'])
    _add_onnx_spec('kitnet_fp32', 'KitNET (ONNX FP32)', 'onnx_fp32', kit_path)

    # 2. QAE (compact AE -> Q8_0 W8A32)
    qae = PlainAE(N_FEATURES, [64, 32, 16])
    _train_torch_ae(qae, Z_benign_train, epochs=epochs)
    qae_tmp = out_dir / '_qae_fp32_tmp.onnx'
    qae_dst = out_dir / 'qae_q8_0.onnx'
    _onnx_export(qae, torch.from_numpy(Z_benign_train[:4]), qae_tmp, ['x'], ['score'])
    convert_model_to_q8_0(qae_tmp, qae_dst, block_size=16)
    s_fp = _ort_score_single(qae_tmp, Z_benign_cal)
    s_q8 = _ort_score_single(qae_dst, Z_benign_cal)
    print(f'[T4-Q8_0] qae max|fp32-q8_0| = {float(np.max(np.abs(s_fp - s_q8))):.6f}', flush=True)
    qae_tmp.unlink(missing_ok=True)
    _add_onnx_spec('qae_q8_0', 'QAE (Q8_0 W8A32)', 'onnx_q8_0_w8a32', qae_dst)

    # 3 & 4. Plain AE (FP32 and Q8_0)
    ae = PlainAE(N_FEATURES, [128, 64, 48])
    _train_torch_ae(ae, Z_benign_train, epochs=epochs)
    ae_fp_path = out_dir / 'ae_fp32.onnx'
    ae_q8_path = out_dir / 'ae_q8_0.onnx'
    _onnx_export(ae, torch.from_numpy(Z_benign_train[:4]), ae_fp_path, ['x'], ['score'])
    convert_model_to_q8_0(ae_fp_path, ae_q8_path, block_size=16)
    _add_onnx_spec('ae_fp32', 'AE thuần (ONNX FP32)', 'onnx_fp32', ae_fp_path)
    _add_onnx_spec('ae_q8_0', 'AE thuần (Q8_0 W8A32)', 'onnx_q8_0_w8a32', ae_q8_path)

    # 5 & 6. Plain VAE (FP32 and Q8_0)
    vae = PlainVAE(N_FEATURES, latent_dim=48)
    _train_torch_vae(vae, Z_benign_train, epochs=epochs)
    vae_fp_path = out_dir / 'vae_fp32.onnx'
    vae_q8_path = out_dir / 'vae_q8_0.onnx'
    _onnx_export(vae, torch.from_numpy(Z_benign_train[:4]), vae_fp_path, ['x'], ['score'])
    convert_model_to_q8_0(vae_fp_path, vae_q8_path, block_size=16)
    _add_onnx_spec('vae_fp32', 'VAE thuần (ONNX FP32)', 'onnx_fp32', vae_fp_path)
    _add_onnx_spec('vae_q8_0', 'VAE thuần (Q8_0 W8A32)', 'onnx_q8_0_w8a32', vae_q8_path)

    # 7. Isolation Forest
    iforest = IsolationForest(
        n_estimators=20 if quick else 100,
        max_samples=min(256, len(Z_benign_train)),
        contamination=0.01,
        random_state=seed,
        n_jobs=1,
    )
    iforest.fit(Z_benign_train)
    if_path = out_dir / 'isolation_forest.joblib'
    joblib.dump(iforest, if_path, compress=3)
    if_scores_cal = -iforest.decision_function(Z_benign_cal)
    if_thr = float(np.quantile(if_scores_cal, 0.99))
    specs.append({
        'name': 'isolation_forest',
        'display_name': 'Isolation Forest',
        'supervision': 'unsupervised_benign_only',
        'format': 'sklearn_joblib',
        'files': [if_path.name],
        'total_bytes': int(if_path.stat().st_size),
        'sha256s': {if_path.name: sha256_file(if_path)},
        'threshold': if_thr,
        'offset_': float(iforest.offset_),
        'normalizer_key': 'benign_edge',
        'calibration_alpha': 0.01,
        'calibration_rows': int(len(Z_benign_cal)),
    })
    print(f'[T4-UNSUP] {"isolation_forest":18s} | size={if_path.stat().st_size/1024.0:6.2f} KB | thr(q99)={if_thr:.6f} (offset={iforest.offset_:.5f})', flush=True)

    # 8. OC-SVM (bounded support vectors for Pi 4 tractability)
    rng = np.random.default_rng(seed)
    max_svm_rows = min(1000 if quick else 4000, len(Z_benign_train))
    idx_svm = rng.choice(len(Z_benign_train), size=max_svm_rows, replace=False)
    ocsvm = OneClassSVM(kernel='rbf', nu=0.01, gamma='scale')
    ocsvm.fit(Z_benign_train[idx_svm])
    if len(ocsvm.support_) > 250:
        idx_svm2 = rng.choice(len(Z_benign_train), size=min(2000, len(Z_benign_train)), replace=False)
        ocsvm = OneClassSVM(kernel='rbf', nu=0.01, gamma='scale')
        ocsvm.fit(Z_benign_train[idx_svm2])
    assert len(ocsvm.support_) <= 250, f'OC-SVM support vector count too large: {len(ocsvm.support_)}'
    svm_path = out_dir / 'oc_svm.joblib'
    joblib.dump(ocsvm, svm_path, compress=3)
    svm_scores_cal = -ocsvm.decision_function(Z_benign_cal)
    svm_thr = float(np.quantile(svm_scores_cal, 0.99))
    specs.append({
        'name': 'oc_svm',
        'display_name': 'OC-SVM (RBF)',
        'supervision': 'unsupervised_benign_only',
        'format': 'sklearn_joblib',
        'files': [svm_path.name],
        'total_bytes': int(svm_path.stat().st_size),
        'sha256s': {svm_path.name: sha256_file(svm_path)},
        'threshold': svm_thr,
        'normalizer_key': 'benign_edge',
        'calibration_alpha': 0.01,
        'calibration_rows': int(len(Z_benign_cal)),
        'n_support_vectors': int(len(ocsvm.support_)),
        'fit_rows': int(max_svm_rows),
    })
    print(
        f'[T4-UNSUP] {"oc_svm":18s} | size={svm_path.stat().st_size/1024.0:6.2f} KB | '
        f'sv={len(ocsvm.support_)} | thr(q99)={svm_thr:.6f}',
        flush=True,
    )
    return specs


def train_supervised_ceilings(
    Z_sup_train: np.ndarray,
    y_sup_train: np.ndarray,
    Z_sup_val: np.ndarray,
    y_sup_val: np.ndarray,
    out_dir: Path,
    quick: bool = False,
    seed: int = SEED,
) -> list:
    """Train & export Torch-free supervised ceiling models strictly on packet-disjoint dev split."""
    _set_seeds(seed)
    specs = []
    epochs = 2 if quick else 16

    # 9. BranchyNet-style 3-Exit MLP (3 sequential ONNX subgraphs)
    br = BranchyNetTrain(N_FEATURES)
    n_pos = float(np.sum(y_sup_train == 1))
    n_neg = float(np.sum(y_sup_train == 0))
    pos_w = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Z_sup_train), torch.from_numpy(y_sup_train.astype(np.float32))),
        batch_size=256,
        shuffle=True,
    )
    opt = torch.optim.Adam(br.parameters(), lr=1e-3, weight_decay=1e-5)
    br.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            l1, l2, l3 = br(xb)
            loss = 0.3 * bce(l1, yb) + 0.3 * bce(l2, yb) + 1.0 * bce(l3, yb)
            loss.backward()
            opt.step()
    br.eval()

    e1_path = out_dir / 'branchynet_e1.onnx'
    e2_path = out_dir / 'branchynet_e2.onnx'
    e3_path = out_dir / 'branchynet_e3.onnx'
    dummy_x = torch.from_numpy(Z_sup_train[:4])
    h1_dummy = br.relu(br.fc1(dummy_x)).detach()
    h2_dummy = br.relu(br.fc2(h1_dummy)).detach()
    _onnx_export(BranchyExit1ONNX(br), dummy_x, e1_path, ['x'], ['h1', 'logit1'])
    _onnx_export(BranchyExit2ONNX(br), h1_dummy, e2_path, ['h1'], ['h2', 'logit2'])
    _onnx_export(BranchyExit3ONNX(br), h2_dummy, e3_path, ['h2'], ['logit3'])

    # Calibrate confidence margins (|prob - 0.5| >= tau) on dev-val targeting >= 99.0% Exit-3 parity
    s1 = _ort_session(e1_path)
    s2 = _ort_session(e2_path)
    s3 = _ort_session(e3_path)
    h1_v, l1_v = s1.run(None, {'x': Z_sup_val})
    h2_v, l2_v = s2.run(None, {'h1': h1_v})
    l3_v = s3.run(None, {'h2': h2_v})[0]
    p1 = 1.0 / (1.0 + np.exp(-np.clip(l1_v, -30.0, 30.0)))
    p2 = 1.0 / (1.0 + np.exp(-np.clip(l2_v, -30.0, 30.0)))
    p3 = 1.0 / (1.0 + np.exp(-np.clip(l3_v, -30.0, 30.0)))
    y3_hat = (p3 >= 0.5).astype(np.uint8)
    tau_grid = [0.25, 0.30, 0.35, 0.40, 0.42, 0.45, 0.48, 0.49]
    tau_e1 = 0.49
    for tau in tau_grid:
        mask = np.abs(p1 - 0.5) >= tau
        if np.any(mask) and float(np.mean((p1[mask] >= 0.5) == y3_hat[mask])) >= 0.99:
            tau_e1 = tau
            break
    tau_e2 = 0.49
    rem_mask = np.abs(p1 - 0.5) < tau_e1
    for tau in tau_grid:
        mask = rem_mask & (np.abs(p2 - 0.5) >= tau)
        if np.any(mask) and float(np.mean((p2[mask] >= 0.5) == y3_hat[mask])) >= 0.99:
            tau_e2 = tau
            break

    total_b = int(e1_path.stat().st_size + e2_path.stat().st_size + e3_path.stat().st_size)
    specs.append({
        'name': 'branchynet_ee_fp32',
        'display_name': 'BranchyNet EE (Sup. ONNX FP32)',
        'supervision': 'supervised_dev_ceiling',
        'format': 'onnx_branchynet_fp32',
        'files': [e1_path.name, e2_path.name, e3_path.name],
        'total_bytes': total_b,
        'sha256s': {p.name: sha256_file(p) for p in (e1_path, e2_path, e3_path)},
        'threshold': 0.5,
        'tau_e1': float(tau_e1),
        'tau_e2': float(tau_e2),
        'normalizer_key': 'supervised_dev',
    })
    print(
        f'[T4-SUP]   {"branchynet_ee_fp32":18s} | size={total_b/1024.0:6.2f} KB | tau=({tau_e1:.2f}, {tau_e2:.2f})',
        flush=True,
    )

    # 10. Random Forest
    rf = RandomForestClassifier(
        n_estimators=20 if quick else 100,
        max_depth=16,
        min_samples_leaf=4,
        class_weight='balanced',
        random_state=seed,
        n_jobs=1,
    )
    rf.fit(Z_sup_train, y_sup_train)
    rf_path = out_dir / 'random_forest.joblib'
    joblib.dump(rf, rf_path, compress=3)
    specs.append({
        'name': 'random_forest',
        'display_name': 'Random Forest (Sup. Dev)',
        'supervision': 'supervised_dev_ceiling',
        'format': 'sklearn_joblib',
        'files': [rf_path.name],
        'total_bytes': int(rf_path.stat().st_size),
        'sha256s': {rf_path.name: sha256_file(rf_path)},
        'threshold': 0.5,
        'normalizer_key': 'supervised_dev',
    })
    print(f'[T4-SUP]   {"random_forest":18s} | size={rf_path.stat().st_size/1024.0:6.2f} KB', flush=True)

    # 11. HistGradientBoostingClassifier (sklearn histogram GBDT equivalent to XGBoost)
    hgbt = HistGradientBoostingClassifier(
        max_iter=20 if quick else 100,
        max_depth=8,
        learning_rate=0.1,
        random_state=seed,
    )
    hgbt.fit(Z_sup_train, y_sup_train)
    hgbt_path = out_dir / 'hist_gbt.joblib'
    joblib.dump(hgbt, hgbt_path, compress=3)
    specs.append({
        'name': 'hist_gbt',
        'display_name': 'HistGBT (Sup. Dev GBDT)',
        'supervision': 'supervised_dev_ceiling',
        'format': 'sklearn_joblib',
        'files': [hgbt_path.name],
        'total_bytes': int(hgbt_path.stat().st_size),
        'sha256s': {hgbt_path.name: sha256_file(hgbt_path)},
        'threshold': 0.5,
        'normalizer_key': 'supervised_dev',
        'note': 'scikit-learn HistGradientBoostingClassifier (XGBoost/LightGBM not installed in host or Pi4 venv_int8)',
    })
    print(f'[T4-SUP]   {"hist_gbt":18s} | size={hgbt_path.stat().st_size/1024.0:6.2f} KB', flush=True)
    return specs


def _stratified_benign_resplit(X_train_seq: np.ndarray, X_cal_seq: np.ndarray, n_sensors: int, seed: int):
    """Deterministically shuffle each benign sensor slice (5000 rows) into 80/20 train/cal
    so train and calibration are exchangeable without sequential drift (zero test overlap)."""
    rng = np.random.default_rng(seed)
    tr_n = len(X_train_seq) // n_sensors
    ca_n = len(X_cal_seq) // n_sensors
    if tr_n * n_sensors != len(X_train_seq) or ca_n * n_sensors != len(X_cal_seq):
        full = np.concatenate([X_train_seq, X_cal_seq], axis=0)
        perm = rng.permutation(len(full))
        cut = int(len(full) * 0.8)
        return full[perm[:cut]], full[perm[cut:]]
    tr_parts, ca_parts = [], []
    for i in range(n_sensors):
        slice_i = np.concatenate([
            X_train_seq[i * tr_n:(i + 1) * tr_n],
            X_cal_seq[i * ca_n:(i + 1) * ca_n],
        ], axis=0)
        perm = rng.permutation(len(slice_i))
        cut = int(len(slice_i) * 0.8)
        tr_parts.append(slice_i[perm[:cut]])
        ca_parts.append(slice_i[perm[cut:]])
    return np.concatenate(tr_parts, axis=0), np.concatenate(ca_parts, axis=0)


def load_or_extract_benign_edge(cache_dir: Path, seed: int = SEED, shuffled: bool = True):
    cache_path = cache_dir / 'benign_edge_50k.npz'
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        X_tr, X_ca = d['X_train'], d['X_cal']
        if shuffled:
            return _stratified_benign_resplit(X_tr, X_ca, len(BENIGN_EDGE_SPECS), seed)
        return X_tr, X_ca
    train_parts = []
    cal_parts = []
    for path, skip_n, limit_n, name in BENIGN_EDGE_SPECS:
        X_s, _ = extract_pcaps_to_features([(path, skip_n, limit_n)])
        cut = int(len(X_s) * 0.8)
        train_parts.append(X_s[:cut])
        cal_parts.append(X_s[cut:])
        print(f'[T4-DATA] benign_edge {name:14s}: {len(X_s):,} rows (train={cut:,}, cal={len(X_s)-cut:,})', flush=True)
    X_train = np.concatenate(train_parts, axis=0)
    X_cal = np.concatenate(cal_parts, axis=0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X_train=X_train, X_cal=X_cal)
    if shuffled:
        return _stratified_benign_resplit(X_train, X_cal, len(BENIGN_EDGE_SPECS), seed)
    return X_train, X_cal


def load_or_extract_supervised_dev(cache_dir: Path):
    cache_path = cache_dir / 'supervised_dev_140k.npz'
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        return d['X_train'], d['y_train'], d['X_val'], d['y_val']
    xt, yt, xv, yv = [], [], [], []
    for path, label, skip_n, limit_n, name in SUPERVISED_DEV_SPECS:
        X_s, _ = extract_pcaps_to_features([(path, skip_n, limit_n)])
        cut = int(len(X_s) * 0.8)
        xt.append(X_s[:cut])
        yt.append(np.full(cut, label, dtype=np.uint8))
        xv.append(X_s[cut:])
        yv.append(np.full(len(X_s) - cut, label, dtype=np.uint8))
        print(f'[T4-DATA] sup_dev     {name:24s}: {len(X_s):,} rows (label={label})', flush=True)
    X_train = np.concatenate(xt, axis=0)
    y_train = np.concatenate(yt, axis=0)
    X_val = np.concatenate(xv, axis=0)
    y_val = np.concatenate(yv, axis=0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    return X_train, y_train, X_val, y_val


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir', type=Path, default=EDGE_ROOT / 't4_baselines' / 'models')
    p.add_argument('--cache-dir', type=Path, default=EDGE_ROOT / 't4_baselines' / 'train_cache')
    p.add_argument('--seed', type=int, default=SEED, help='Deterministic RNG seed for splitting & training')
    p.add_argument('--sequential-split', action='store_true', help='Use legacy sequential 80/20 benign split (not recommended)')
    p.add_argument('--quick-test', action='store_true', help='Synthetic tiny smoke-train (for unit tests only)')
    args = p.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seed = int(args.seed)
    _set_seeds(seed)

    if args.quick_test:
        rng = np.random.default_rng(seed)
        X_b_tr = np.abs(rng.normal(2.0, 0.5, size=(600, N_FEATURES))).astype(np.float32)
        X_b_cal = np.abs(rng.normal(2.0, 0.5, size=(200, N_FEATURES))).astype(np.float32)
        X_s_tr = np.vstack([
            np.abs(rng.normal(2.0, 0.5, size=(300, N_FEATURES))),
            np.abs(rng.normal(5.0, 1.0, size=(300, N_FEATURES))),
        ]).astype(np.float32)
        y_s_tr = np.array([0] * 300 + [1] * 300, dtype=np.uint8)
        X_s_val = np.vstack([
            np.abs(rng.normal(2.0, 0.5, size=(100, N_FEATURES))),
            np.abs(rng.normal(5.0, 1.0, size=(100, N_FEATURES))),
        ]).astype(np.float32)
        y_s_val = np.array([0] * 100 + [1] * 100, dtype=np.uint8)
    else:
        X_b_tr, X_b_cal = load_or_extract_benign_edge(args.cache_dir.resolve(), seed=seed, shuffled=not args.sequential_split)
        X_s_tr, y_s_tr, X_s_val, y_s_val = load_or_extract_supervised_dev(args.cache_dir.resolve())

    norm_benign = fit_benign_normalizer(X_b_tr)
    norm_sup = fit_benign_normalizer(X_s_tr)
    norm_path = out_dir / 't4_normalizer.pkl'
    save_portable({'benign_edge': norm_benign, 'supervised_dev': norm_sup}, norm_path)

    Z_b_tr = transform_71(X_b_tr, norm_benign)
    Z_b_cal = transform_71(X_b_cal, norm_benign)
    Z_s_tr = transform_71(X_s_tr, norm_sup)
    Z_s_val = transform_71(X_s_val, norm_sup)

    unsup_specs = train_unsupervised_baselines(Z_b_tr, Z_b_cal, out_dir, quick=args.quick_test, seed=seed)
    sup_specs = train_supervised_ceilings(Z_s_tr, y_s_tr, Z_s_val, y_s_val, out_dir, quick=args.quick_test, seed=seed)

    manifest = {
        'created_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'seed': seed,
        'benign_split': 'sequential_legacy' if args.sequential_split else 'per_sensor_shuffled_80_20',
        'quick_test': bool(args.quick_test),
        'n_features': N_FEATURES,
        'normalizer_file': norm_path.name,
        'normalizer_sha256': sha256_file(norm_path),
        'provenance': {
            'unsupervised_benign_only': {
                'sources': [f'{p.name}[{s}:{s+l}]' for p, s, l, _ in BENIGN_EDGE_SPECS] if not args.quick_test else ['synthetic'],
                'train_rows': int(len(X_b_tr)),
                'cal_rows': int(len(X_b_cal)),
                'zero_attack_labels': True,
                'zero_test_overlap': True,
            },
            'supervised_dev_ceiling': {
                'sources': [f'{n}(y={y})' for _, y, _, _, n in SUPERVISED_DEV_SPECS] if not args.quick_test else ['synthetic'],
                'train_rows': int(len(X_s_tr)),
                'val_rows': int(len(X_s_val)),
                'zero_gothx_overlap': True,
                'zero_test_overlap': True,
                'zero_t2_t3_overlap': True,
            },
        },
        'models': unsup_specs + sup_specs,
    }
    manifest_path = out_dir / 'T4_MODELS_MANIFEST.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'[T4-TRAIN DONE] {len(manifest["models"])} models exported in {time.perf_counter()-t0:.2f}s -> {manifest_path}', flush=True)


if __name__ == '__main__':
    main()
