#!/usr/bin/env python3
"""Static, benign-only GAN-VAE baseline for DNN-EdgeIIoT-dataset.csv.

Kaggle usage: python /kaggle/input/YOUR_CODE_DATASET/edge_ganvae_baseline_v3.py
The CSV is discovered under /kaggle/input; output goes to /kaggle/working/edge_baseline_results_v3.
If several matching CSVs exist, specify --csv /kaggle/input/.../DNN-EdgeIIoT-dataset.csv.
This is an in-distribution ROW holdout: exact duplicate benign vectors can span
train/validation/test, so numbers are not a session-independent estimate.
Requires: numpy, pandas, scikit-learn, torch.
This is a static benchmark; CSV row order is grouped by attack family, not a drift stream.
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Deliberately omit labels, timestamps, addresses, content, packet IDs, and
# HTTP fields observed only in attacks. Compare alternative groups as ablations.
FEATURES = [
    'arp.opcode', 'arp.hw.size',
    'tcp.connection.fin', 'tcp.connection.rst', 'tcp.connection.syn',
    'tcp.connection.synack', 'tcp.dstport', 'tcp.flags', 'tcp.flags.ack',
    'tcp.len', 'udp.port', 'udp.time_delta', 'dns.qry.qu',
    'dns.retransmission', 'dns.retransmit_request',
    'mqtt.conflag.cleansess', 'mqtt.conflags', 'mqtt.hdrflags',
    'mqtt.len', 'mqtt.msgtype', 'mqtt.proto_len', 'mqtt.topic_len',
    'mqtt.ver', 'mbtcp.len', 'mbtcp.unit_id',
]


class VAE(nn.Module):
    def __init__(self, n, latent):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n, 128), nn.ReLU(),
                                     nn.Linear(128, 64), nn.ReLU())
        self.mu = nn.Linear(64, latent)
        self.logvar = nn.Linear(64, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, 64), nn.ReLU(),
                                     nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, n))

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.mu(h), self.logvar(h).clamp(-12, 12)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return self.decoder(z), mu, logvar


class Discriminator(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)


def scores(model, data, device, batch_size):
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(data), batch_size):
            x = torch.from_numpy(data[start:start + batch_size]).to(device)
            reconstruction, _, _ = model(x)
            output.append(((reconstruction - x) ** 2).mean(1).cpu().numpy())
    return np.concatenate(output) if output else np.empty(0)


def random_row_split(fingerprints, seed):
    """Reproducible row split for an in-distribution static baseline."""
    total = len(fingerprints)
    targets = (total * 70 // 100, total * 15 // 100)
    rng = np.random.default_rng(seed)
    order = rng.permutation(total)
    assigned = np.empty(total, dtype=np.uint8)
    assigned[order[:targets[0]]] = 0
    assigned[order[targets[0]:sum(targets)]] = 1
    assigned[order[sum(targets):]] = 2
    unique, sizes = np.unique(fingerprints, return_counts=True)
    train_vectors = np.unique(fingerprints[assigned == 0])
    val_overlap = np.isin(fingerprints[assigned == 1], train_vectors)
    test_overlap = np.isin(fingerprints[assigned == 2], train_vectors)
    return assigned, {
        'unique_benign_feature_vectors': int(len(unique)),
        'largest_identical_benign_group': int(sizes.max()),
        'fraction_validation_rows_identical_to_a_train_vector': float(val_overlap.mean()),
        'fraction_test_benign_rows_identical_to_a_train_vector': float(test_overlap.mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, help='CSV path; auto-detected on Kaggle if omitted')
    p.add_argument('--out', type=Path, default=Path('/kaggle/working/edge_baseline_results_v3')
                   if Path('/kaggle/working').is_dir() else Path('edge_baseline_results_v3'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--latent', type=int, default=32)
    p.add_argument('--fpr-target', type=float, default=0.01)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--chunk-size', type=int, default=50000)
    args = p.parse_args()
    if args.csv is None:
        kaggle_input = Path('/kaggle/input')
        candidates = sorted(path for path in kaggle_input.rglob('*.csv')
                            if path.name.lower() == 'dnn-edgeiiot-dataset.csv') if kaggle_input.is_dir() else []
        if len(candidates) != 1:
            p.error(f'Expected exactly one DNN-EdgeIIoT-dataset.csv under /kaggle/input, '
                    f'found {len(candidates)}. Pass --csv explicitly. Matches: {candidates}')
        args.csv = candidates[0]
    if not args.csv.is_file():
        p.error(f'CSV not found: {args.csv}')
    if not (0 < args.fpr_target < 1):
        p.error('--fpr-target must be between 0 and 1')
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('CSV:', args.csv, 'Output:', args.out, 'Device:', device, flush=True)

    # The v2 group holdout was balanced by count but made validation/test
    # contain different feature profiles. Here we estimate within-distribution
    # packet performance and explicitly measure exact train/holdout overlap.
    benign_parts, fingerprint_parts, attack_parts, attack_fingerprint_parts = [], [], [], []
    attack_types = []
    bad_values = Counter()
    for chunk in pd.read_csv(args.csv, usecols=['Attack_label', 'Attack_type', *FEATURES],
                             dtype='string', keep_default_na=False, chunksize=args.chunk_size):
        label = chunk['Attack_label'].str.strip()
        if (~label.isin(['0', '1'])).any():
            raise ValueError('Attack_label contains a value other than 0 or 1')
        raw = chunk[FEATURES].apply(lambda col: pd.to_numeric(col.str.strip(), errors='coerce'))
        values = raw.to_numpy(dtype=np.float64, na_value=np.nan)
        for col in FEATURES:
            bad_values[col] += int(raw[col].isna().sum())
        values[~np.isfinite(values)] = np.nan
        # Numeric canonicalization means textual 0 and 0.0 hash alike.
        # NaN is a fixed sentinel solely for the split key; imputation is fitted later.
        fingerprint = pd.util.hash_pandas_object(
            pd.DataFrame(np.nan_to_num(values, nan=-9.87654321e30), columns=FEATURES),
            index=False).to_numpy(dtype=np.uint64)
        benign = label.to_numpy() == '0'
        if benign.any():
            benign_parts.append(values[benign].astype(np.float32))
            fingerprint_parts.append(fingerprint[benign])
        if (~benign).any():
            attack_parts.append(values[~benign].astype(np.float32))
            attack_fingerprint_parts.append(fingerprint[~benign])
        attack_types.extend(chunk.loc[~benign, 'Attack_type'].astype(str).str.strip().tolist())
    benign_values = np.concatenate(benign_parts)
    fingerprints = np.concatenate(fingerprint_parts)
    assignment, split_diagnostics = random_row_split(fingerprints, args.seed)
    attack_fingerprints = np.concatenate(attack_fingerprint_parts)
    attack_matches_benign = np.isin(attack_fingerprints, np.unique(fingerprints))
    del benign_parts, fingerprint_parts, fingerprints
    data = {
        'train': benign_values[assignment == 0],
        'val': benign_values[assignment == 1],
        'test_normal': benign_values[assignment == 2],
        'test_attack': np.concatenate(attack_parts),
    }
    del benign_values, attack_parts, attack_fingerprint_parts, attack_fingerprints, assignment
    counts = {k: len(v) for k, v in data.items()}
    if any(n == 0 for n in counts.values()):
        raise ValueError(f'Empty split: {counts}')
    print('Split counts:', dict(counts), 'device:', device, flush=True)
    print('Row split diagnostics:', split_diagnostics, flush=True)
    print('Fraction of attack rows identical to a benign feature vector:',
          float(attack_matches_benign.mean()), flush=True)
    print('Nonnumeric values:', {k: v for k, v in bad_values.items() if v}, flush=True)

    # Median and scaler are learned from benign train only. Constant train
    # columns are removed; all other columns retain the same order everywhere.
    train = data['train']
    median = np.nanmedian(train, axis=0)
    if not np.isfinite(median).all():
        raise ValueError('A train feature contains no finite values')
    for key, values in data.items():
        missing = ~np.isfinite(values)
        if missing.any():
            values[missing] = median[np.where(missing)[1]]
    keep = np.var(train, axis=0) > 1e-12
    if not keep.any():
        raise ValueError('No varying benign train features')
    used = [name for name, flag in zip(FEATURES, keep) if flag]
    scaler = StandardScaler().fit(train[:, keep])
    scaled = {k: scaler.transform(v[:, keep]).astype(np.float32)
              for k, v in data.items()}
    del data
    if not all(np.isfinite(v).all() for v in scaled.values()):
        raise ValueError('Nonfinite values remain after preprocessing')
    print('Features used:', used, flush=True)

    loader = DataLoader(TensorDataset(torch.from_numpy(scaled['train'])),
                        batch_size=args.batch_size, shuffle=True)
    vae = VAE(len(used), args.latent).to(device)
    disc = Discriminator(len(used)).to(device)
    vo = torch.optim.Adam(vae.parameters(), lr=0.001)
    do = torch.optim.Adam(disc.parameters(), lr=0.001)
    bce = nn.BCEWithLogitsLoss()
    best_val = float('inf')
    stale = 0
    checkpoint = args.out / 'best_ganvae.pt'
    started = time.time()
    for epoch in range(args.epochs):
        vae.train()
        disc.train()
        recon_total = kl_total = adv_total = 0.0
        kl_weight = 0.01 * min(1.0, (epoch + 1) / 20)
        adv_weight = 0.1 if epoch >= 5 else 0.0
        for (x_cpu,) in loader:
            x = x_cpu.to(device)
            if adv_weight:
                for param in disc.parameters():
                    param.requires_grad_(True)
                with torch.no_grad():
                    fake, _, _ = vae(x)
                do.zero_grad(set_to_none=True)
                dloss = bce(disc(x), torch.ones((len(x), 1), device=device) * 0.8)
                dloss += bce(disc(fake.detach()), torch.zeros((len(x), 1), device=device) + 0.2)
                dloss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                do.step()
                for param in disc.parameters():
                    param.requires_grad_(False)
            vo.zero_grad(set_to_none=True)
            fake, mu, logvar = vae(x)
            recon = ((fake - x) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1)).mean()
            adv = bce(disc(fake), torch.ones((len(x), 1), device=device)) if adv_weight else x.new_zeros(())
            loss = recon + kl_weight * kl + adv_weight * adv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            vo.step()
            recon_total += float(recon.detach())
            kl_total += float(kl.detach())
            adv_total += float(adv.detach())
        val_scores = scores(vae, scaled['val'], device, args.batch_size)
        val_mean = float(val_scores.mean())
        print(f'Epoch {epoch + 1}: recon={recon_total / len(loader):.5g} '
              f'kl={kl_total / len(loader):.5g} adv={adv_total / len(loader):.5g} '
              f'val_mse={val_mean:.5g}', flush=True)
        if np.isfinite(val_mean) and val_mean < best_val - 1e-7:
            best_val, stale = val_mean, 0
            torch.save({'model': vae.state_dict(), 'discriminator': disc.state_dict(),
                        'features': used, 'feature_candidates': FEATURES,
                        'median': median.tolist(), 'scaler_mean': scaler.mean_.tolist(),
                        'scaler_scale': scaler.scale_.tolist(),
                        'epoch': epoch + 1, 'seed': args.seed}, checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                print('Early stopping', flush=True)
                break
    if not checkpoint.exists():
        raise RuntimeError('No finite validation checkpoint was saved')
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    vae.load_state_dict(state['model'])
    val_scores = scores(vae, scaled['val'], device, args.batch_size)
    threshold = float(np.quantile(val_scores, 1 - args.fpr_target, method='higher'))
    normal_scores = scores(vae, scaled['test_normal'], device, args.batch_size)
    attack_scores = scores(vae, scaled['test_attack'], device, args.batch_size)
    truth = np.r_[np.zeros(len(normal_scores), dtype=int),
                  np.ones(len(attack_scores), dtype=int)]
    all_scores = np.r_[normal_scores, attack_scores]
    predictions = (all_scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, average='binary', zero_division=0)
    family = {}
    for name in sorted(set(attack_types)):
        mask = np.asarray(attack_types) == name
        family[name] = {'count': int(mask.sum()),
                        'recall': float(np.mean(attack_scores[mask] > threshold)),
                        'fraction_identical_to_any_benign_vector': float(np.mean(attack_matches_benign[mask]))}
    report = {
        'note': 'Static anomaly benchmark; no concept drift established.',
        'csv': str(args.csv), 'seed': args.seed, 'device': str(device),
        'split': dict(counts), 'split_rule': 'seeded random benign ROW split 70/15/15; all attacks test, never tuned',
        'split_diagnostics': split_diagnostics,
        'attack_fraction_identical_to_any_benign_vector': float(attack_matches_benign.mean()),
        'caveat': 'Repeated identical benign packets can occur in train and validation/test. This estimates in-distribution packet performance, can be optimistic, and is neither session-independent nor chronological. Compare v2 grouped holdout separately.',
        'features': used, 'excluded_constant_on_train': [f for f, k in zip(FEATURES, keep) if not k],
        'invalid_numeric_counts': dict(bad_values), 'best_epoch': state['epoch'],
        'validation_mean_mse': best_val, 'fpr_target': args.fpr_target,
        'validation_fpr': float(np.mean(val_scores > threshold)),
        'threshold': threshold, 'test_fpr': float(fp / (fp + tn)),
        'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
        'accuracy': float(accuracy_score(truth, predictions)),
        'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
        'auroc': float(roc_auc_score(truth, all_scores)),
        'auprc': float(average_precision_score(truth, all_scores)),
        'family_recall': family, 'elapsed_seconds': time.time() - started,
    }
    (args.out / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('threshold', 'validation_fpr', 'test_fpr',
          'confusion_matrix', 'precision', 'recall', 'f1', 'auroc', 'auprc')}, indent=2), flush=True)
    print('Saved:', checkpoint, args.out / 'metrics.json', flush=True)


if __name__ == '__main__':
    main()
