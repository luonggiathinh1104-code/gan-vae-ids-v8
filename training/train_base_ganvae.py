# -*- coding: utf-8 -*-
"""Stage-1 Standalone Training: Benign-Only GAN-VAE (`VAE(71, 32)` + `Discriminator(71)`).

Trains strictly on benign Edge IoT PCAPs inside `datasets/train_benign_edge/` (0 attack labels),
fits the log1p normalizer + score divisors + q99.9 threshold, and writes `ganvae_base.pt`
and `ganvae_base_meta.json` to `--out`.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
EDGE_ROOT = REPO_ROOT / 'V8_1_edge_int8'
VENDOR_DIR = REPO_ROOT / 'checkpoints' / 'source_v8_eefp' / 'runtime' / 'vendor'
sys.path.insert(0, str(EDGE_ROOT))
sys.path.insert(0, str(VENDOR_DIR))

from edge_ganvae_baseline_v3 import Discriminator, VAE
from t4_feature_extract import N_FEATURES, extract_pcaps_to_features, fit_benign_normalizer, transform_71


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=REPO_ROOT / 'datasets' / 'train_benign_edge')
    p.add_argument('--out', type=Path, default=REPO_ROOT / 'outputs' / 'base_ganvae_trained')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--max-per-file', type=int, default=0, help='Optional cap per PCAP (0 = all packets)')
    p.add_argument('--seed', type=int, default=20261102)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    pcaps = sorted(args.data_dir.glob('*.pcap'))
    if not pcaps:
        raise FileNotFoundError(f'No .pcap files found in {args.data_dir}')
    specs = [(fp, 0, int(args.max_per_file)) for fp in pcaps]
    t0 = time.perf_counter()
    X_raw, ext_s = extract_pcaps_to_features(specs, window_size=1000)
    norm = fit_benign_normalizer(X_raw)
    X_norm = transform_71(X_raw, norm)

    n = len(X_norm)
    idx = np.arange(n)
    np.random.shuffle(idx)
    n_train = int(n * 0.80)
    n_val = int(n * 0.10)
    X_tr = X_norm[idx[:n_train]]
    X_va = X_norm[idx[n_train:n_train + n_val]]
    X_ca = X_norm[idx[n_train + n_val:]]

    vae = VAE(N_FEATURES, 32)
    disc = Discriminator(N_FEATURES)
    opt_v = torch.optim.Adam(vae.parameters(), lr=args.lr)
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr)), batch_size=args.batch_size, shuffle=True)

    best_val = float('inf')
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        vae.train()
        kl_w = 0.01 * min(1.0, epoch / 20.0)
        adv_w = 0.10 if epoch >= 5 else 0.0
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
        history.append({'epoch': epoch, 'train_recon_sum': round(tr_rec / max(1, steps), 5), 'val_mse': round(val_mse, 6)})
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f'[BASE-GANVAE] epoch={epoch:3d}/{args.epochs} train_rec={tr_rec/max(1,steps):.4f} val_mse={val_mse:.6f}', flush=True)

    vae.load_state_dict(best_state)
    vae.eval()
    with torch.inference_mode():
        xc = torch.from_numpy(X_ca)
        fc, _, _ = vae(xc)
        rec_c = np.log1p((fc - xc).square().mean(1).numpy())
        maxz_c = np.max(np.abs(X_ca), axis=1)
    div = np.array([max(1e-6, float(np.quantile(rec_c, 0.99))), max(1e-6, float(np.quantile(maxz_c, 0.99)))], dtype=np.float64)
    scores_c = np.column_stack([rec_c, maxz_c]) / div
    threshold = float(np.quantile(scores_c.max(axis=1), 0.999))

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / 'ganvae_base.pt'
    torch.save({
        'vae_state_dict': best_state,
        'normalizer': norm,
        'score_divisors': div.tolist(),
        'threshold_q999': threshold,
        'n_features': N_FEATURES,
        'latent_dim': 32,
        'seed': args.seed,
        'epochs': args.epochs,
        'packets_total': n,
    }, ckpt)
    meta = {
        'model': 'GAN-VAE Base (Stage 1, benign-only)',
        'supervision': 'unsupervised_benign_only',
        'attack_labels_used': 0,
        'pcaps': [fp.name for fp in pcaps],
        'packets_total': n,
        'split_counts': {'train': len(X_tr), 'val': len(X_va), 'cal': len(X_ca)},
        'best_val_mse': round(best_val, 6),
        'score_divisors': div.tolist(),
        'threshold_q999': round(threshold, 6),
        'extract_seconds': round(ext_s, 2),
        'total_seconds': round(time.perf_counter() - t0, 2),
        'ckpt_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        'history_tail': history[-5:],
    }
    (args.out / 'ganvae_base_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'[BASE-GANVAE DONE] {ckpt} | val_mse={best_val:.6f} | thr={threshold:.4f}', flush=True)


if __name__ == '__main__':
    main()
