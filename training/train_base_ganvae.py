# -*- coding: utf-8 -*-
"""Stage-1 Standalone Training: Exact `edge-only-frozen-v1` Benign-Only GAN-VAE.

Matches the frozen source model contract with zero shortcuts:
  - Architecture: `VAE(71, 48)` + `Discriminator(71)`
  - Hyperparams : `seed=104`, `beta=0.001`, `adv=0.01`, `lr=1e-3`, `epochs=100`,
                  early stopping `patience=10`, `min_delta=1e-7`
  - Normalizer  : robust `center = median(log1p(X_train))`,
                  `scale = max(q99(log1p(X_train)) - q01(log1p(X_train)), 1.0)`
  - Constant sup: `constant_indices`, `constant_values` learned on benign train
  - 3 channels  : `[log1p(MSE), log1p(Mahalanobis(mu; LedoitWolf)), log1p(1-NN(x[:56]))]`
  - Calibration : 3-channel `divisors` (q99 with floors `[1e-5, 1e-3, 0.05]`),
                  `threshold` (q99 on held-out benign calibration)
  - Output      : drop-in `BenignIDS`-compatible `model.joblib` (all 14 exact keys)
                  + `ganvae_base_meta.json`

Supports both the bundled 50,000-packet `datasets/train_benign_edge/` slice set
and full external benign Edge captures via `--data-dir /path/to/DNN_EDGE_PCAP`.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
EDGE_ROOT = REPO_ROOT / 'V8_1_edge_int8'
SOURCE_RT = REPO_ROOT / 'checkpoints' / 'source_v8_eefp' / 'runtime'
VENDOR_DIR = SOURCE_RT / 'vendor'

sys.path.insert(0, str(EDGE_ROOT))
sys.path.insert(0, str(SOURCE_RT))
sys.path.insert(0, str(VENDOR_DIR))

from edge_ganvae_baseline_v3 import Discriminator, VAE
from runtime.core.features import FEATURES
from t4_feature_extract import N_FEATURES, extract_pcaps_to_features

BENIGN_EDGE_ALLOWLIST = {
    'distance', 'flame_sensor', 'heart_rate', 'ir_receiver', 'modbus',
    'phvalue', 'soil_moisture', 'sound_sensor', 'temperature_and_humidity', 'water_level',
}


def _transform(raw: np.ndarray, norm: dict) -> np.ndarray:
    return ((np.log1p(raw) - norm['center']) / norm['scale']).astype(np.float32)


def _select_benign_pcaps(data_dir: Path) -> list:
    all_pcaps = sorted(list(data_dir.glob('*.pcap')) + list(data_dir.glob('*.pcapng')))
    if not all_pcaps:
        raise FileNotFoundError(f'No .pcap/.pcapng files found in {data_dir}')
    # If pointing at a full external DNN_EDGE_PCAP folder containing attacks, keep benign sensors only
    filtered = []
    for fp in all_pcaps:
        stem = fp.stem.lower()
        if any(tok in stem for tok in ('attack', 'ddos', 'flood', 'mitm', 'ransom', 'backdoor', 'scan', 'sql', 'xss', 'brute', 'malaria', 'slowite', 'malformed')):
            continue
        if data_dir.resolve() == (REPO_ROOT / 'datasets' / 'train_benign_edge').resolve() or stem in BENIGN_EDGE_ALLOWLIST:
            filtered.append(fp)
    return filtered if filtered else all_pcaps


def _score_3ch(vae: VAE, X_norm: np.ndarray, center: np.ndarray, precision: np.ndarray, knn: NearestNeighbors, batch_size: int = 8192):
    vae.eval()
    recs, mus = [], []
    with torch.inference_mode():
        for start in range(0, len(X_norm), batch_size):
            xb = torch.from_numpy(X_norm[start:start + batch_size])
            mu = vae.mu(vae.encoder(xb))
            fb = vae.decoder(mu)
            recs.append(np.log1p((fb - xb).square().mean(1).numpy()))
            mus.append(mu.numpy())
    rec = np.concatenate(recs).astype(np.float64)
    mu_all = np.concatenate(mus, axis=0).astype(np.float64)
    d = mu_all - center
    maha = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', d, precision, d), 0.0))
    nearest = np.log1p(knn.kneighbors(X_norm[:, :56], return_distance=True)[0][:, 0])
    return np.column_stack([rec, maha, nearest]), mu_all


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=REPO_ROOT / 'datasets' / 'train_benign_edge')
    p.add_argument('--out', type=Path, default=REPO_ROOT / 'outputs' / 'base_ganvae_trained')
    p.add_argument('--latent', type=int, default=48)
    p.add_argument('--beta', type=float, default=0.001)
    p.add_argument('--adv', type=float, default=0.01)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--max-per-file', type=int, default=0, help='Optional cap per PCAP (0 = all packets)')
    p.add_argument('--seed', type=int, default=104)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    pcaps = _select_benign_pcaps(args.data_dir)
    specs = [(fp, 0, int(args.max_per_file)) for fp in pcaps]
    t0 = time.perf_counter()
    print(f'[BASE-GANVAE] Extracting 71 features from {len(pcaps)} benign PCAP(s) in {args.data_dir}...', flush=True)
    X_raw, ext_s = extract_pcaps_to_features(specs, window_size=1000)
    X_raw = np.ascontiguousarray(X_raw, dtype=np.float32)

    # Disjoint train / validation / calibration split (70% / 15% / 15%)
    rng = np.random.default_rng(args.seed)
    n = len(X_raw)
    idx = rng.permutation(n)
    a = int(n * 0.70)
    b = int(n * 0.85)
    X_tr_raw = X_raw[idx[:a]]
    X_va_raw = X_raw[idx[a:b]]
    X_ca_raw = X_raw[idx[b:]]

    # Exact robust normalizer & constant support learned strictly on benign train
    logged_tr = np.log1p(X_tr_raw)
    norm = {
        'center': np.median(logged_tr, axis=0).astype(np.float32),
        'scale': np.maximum(np.quantile(logged_tr, 0.99, axis=0) - np.quantile(logged_tr, 0.01, axis=0), 1.0).astype(np.float32),
    }
    const_mask = (np.ptp(X_tr_raw, axis=0) <= 1e-12)
    constant_indices = np.flatnonzero(const_mask).astype(int).tolist()
    constant_values = X_tr_raw[0, const_mask].astype(np.float32).tolist() if constant_indices else []

    X_tr = _transform(X_tr_raw, norm)
    X_va = _transform(X_va_raw, norm)
    X_ca = _transform(X_ca_raw, norm)

    vae = VAE(N_FEATURES, args.latent)
    disc = Discriminator(N_FEATURES)
    opt_v = torch.optim.Adam(vae.parameters(), lr=args.lr)
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr)), batch_size=args.batch_size, shuffle=True)

    best_val = float('inf')
    best_epoch = 0
    stale = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        vae.train()
        kl_w = args.beta * min(1.0, epoch / 20.0)
        adv_w = args.adv if epoch >= 5 else 0.0
        tr_rec = 0.0
        steps = 0
        for (batch,) in loader:
            if adv_w > 0.0:
                for prm in disc.parameters():
                    prm.requires_grad_(True)
                with torch.no_grad():
                    fake, _, _ = vae(batch)
                opt_d.zero_grad(set_to_none=True)
                d_loss = bce(disc(batch), torch.full((len(batch), 1), 0.8))
                d_loss = d_loss + bce(disc(fake), torch.full((len(batch), 1), 0.2))
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                opt_d.step()
                for prm in disc.parameters():
                    prm.requires_grad_(False)
            opt_v.zero_grad(set_to_none=True)
            fake, mu, logvar = vae(batch)
            rec = (fake - batch).square().sum(1).mean()
            kl = (-0.5 * (1.0 + logvar - mu.square() - logvar.exp()).sum(1)).mean()
            adv = bce(disc(fake), torch.ones((len(batch), 1))) if adv_w > 0.0 else batch.new_zeros(())
            loss = rec + kl_w * kl + adv_w * adv
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt_v.step()
            tr_rec += float(rec.item())
            steps += 1

        vae.eval()
        with torch.inference_mode():
            xb = torch.from_numpy(X_va)
            fb, _, _ = vae(xb)
            val_mse = float((fb - xb).square().mean().item())
        history.append({
            'epoch': epoch,
            'train_recon_sum': round(tr_rec / max(1, steps), 5),
            'val_mse': round(val_mse, 7),
            'seconds': round(time.perf_counter() - ep_t0, 2),
        })
        if np.isfinite(val_mse) and val_mse < best_val - 1e-7:
            best_val = val_mse
            best_epoch = epoch
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or stale >= args.patience:
            print(
                f'[BASE-GANVAE] epoch={epoch:3d}/{args.epochs} train_rec={tr_rec/max(1,steps):.4f} '
                f'val_mse={val_mse:.7f} best={best_val:.7f} (stale={stale}/{args.patience})',
                flush=True,
            )
        if stale >= args.patience:
            break

    vae.load_state_dict(best_state)
    vae.eval()

    # Fit exact 3-channel statistical support (LedoitWolf Mahalanobis + KD-Tree prototypes on x[:, :56])
    with torch.inference_mode():
        mu_tr_list = []
        rec_tr_list = []
        for start in range(0, len(X_tr), 8192):
            xb = torch.from_numpy(X_tr[start:start + 8192])
            mu = vae.mu(vae.encoder(xb))
            fb = vae.decoder(mu)
            mu_tr_list.append(mu.numpy())
            rec_tr_list.append(np.log1p((fb - xb).square().mean(1).numpy()))
    mu_tr = np.concatenate(mu_tr_list, axis=0).astype(np.float64)
    lw = LedoitWolf().fit(mu_tr)
    evals, evecs = np.linalg.eigh(lw.covariance_)
    evals = np.maximum(evals, max(1e-6, float(evals.max()) * 0.01))
    latent_center = lw.location_.astype(np.float32)
    latent_precision = ((evecs / evals) @ evecs.T).astype(np.float32)

    prototypes = np.unique(X_tr[:, :56], axis=0).astype(np.float32)
    knn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree', n_jobs=1).fit(prototypes)

    # Fit 3-channel divisors on benign train (q99 with floors [1e-5, 1e-3, 0.05])
    ref_n = min(len(X_tr), 100000)
    ref_idx = rng.choice(len(X_tr), ref_n, replace=False) if len(X_tr) > ref_n else np.arange(len(X_tr))
    ch_ref, _ = _score_3ch(vae, X_tr[ref_idx], latent_center.astype(np.float64), latent_precision.astype(np.float64), knn)
    divisors = np.maximum(np.quantile(ch_ref, 0.99, axis=0), np.array([1e-5, 1e-3, 0.05], dtype=np.float64))

    # Calibrate scalar threshold on held-out benign calibration split (q99)
    ch_cal, _ = _score_3ch(vae, X_ca, latent_center.astype(np.float64), latent_precision.astype(np.float64), knn)
    scores_cal = (ch_cal / divisors).max(axis=1)
    threshold = float(np.quantile(scores_cal, 0.99, method='higher'))

    bundle = {
        'version': 'edge-only-frozen-v1',
        'features': list(FEATURES),
        'model': best_state,
        'latent': int(args.latent),
        'config': {
            'seed': int(args.seed),
            'latent': int(args.latent),
            'beta': float(args.beta),
            'adv': float(args.adv),
        },
        'normalizer': norm,
        'latent_center': latent_center,
        'latent_precision': latent_precision,
        'prototypes': prototypes,
        'divisors': divisors,
        'threshold': threshold,
        'constant_indices': constant_indices,
        'constant_values': constant_values,
        'training': 'known benign only; no supervised classification head',
    }

    args.out.mkdir(parents=True, exist_ok=True)
    model_path = args.out / 'model.joblib'
    joblib.dump(bundle, model_path)

    # Verify drop-in compatibility with BenignIDS
    from model import BenignIDS
    ids_check = BenignIDS(model_path)
    out_check = ids_check.predict(X_raw[:min(32, len(X_raw))])
    assert len(out_check['score']) == min(32, len(X_raw))

    meta = {
        'model': 'GAN-VAE Base (exact edge-only-frozen-v1 contract, Stage 1 benign-only)',
        'version': bundle['version'],
        'supervision': 'unsupervised_benign_only',
        'attack_labels_used': 0,
        'pcaps': [fp.name for fp in pcaps],
        'packets_total': n,
        'split_counts': {'train': len(X_tr), 'val': len(X_va), 'cal': len(X_ca)},
        'config': bundle['config'],
        'epochs_run': len(history),
        'best_epoch': best_epoch,
        'best_val_mse': round(best_val, 7),
        'prototypes_count': int(len(prototypes)),
        'constant_indices_count': len(constant_indices),
        'divisors': [float(x) for x in divisors],
        'threshold': round(threshold, 6),
        'benign_ids_smoke_verified': True,
        'extract_seconds': round(ext_s, 2),
        'total_seconds': round(time.perf_counter() - t0, 2),
        'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'history': history,
    }
    (args.out / 'ganvae_base_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(
        f'[BASE-GANVAE DONE] {model_path} | best_ep={best_epoch}/{len(history)} '
        f'| val_mse={best_val:.7f} | proto={len(prototypes)} | thr={threshold:.4f} | BenignIDS=OK',
        flush=True,
    )


if __name__ == '__main__':
    main()
