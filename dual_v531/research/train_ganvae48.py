# -*- coding: utf-8 -*-
"""Stage 2 — Train 48-feature flow-isolated GAN-VAE + Discriminator, fit Exit-1 head (128->16),
export 4 FP32 ONNX graphs, compute var_edge_loc(48), and fit Stage-1 SimilarityMetricV50.

Ported faithfully from Dual V4.3 (GAN-VAE + Discriminator + Exit-1 ridge + ONNX export)
and Dual V4.5a (var_edge_loc + SimilarityMetricV50).
"""
import argparse
import inspect
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research.common import (
    import_dual_v531_runtime,
    make_ort_session,
    ort_run_batched,
    sha256_file,
    utc_now_iso,
    write_json,
)
import numpy as np
import onnx
import scipy.linalg
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn


class VAE48(nn.Module):
    def __init__(self, input_dim: int = 48, latent_dim: int = 48, lv_min: float = -10.0, lv_max: float = 6.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.lv_min = float(lv_min)
        self.lv_max = float(lv_max)
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.mu = nn.Linear(64, self.latent_dim)
        self.logvar = nn.Linear(64, self.latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, self.input_dim),
        )

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h).clamp(self.lv_min, self.lv_max)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return self.decoder(z), mu, logvar


class EncoderMuOnly48(nn.Module):
    def __init__(self, vae: VAE48):
        super().__init__()
        self.encoder = vae.encoder
        self.mu = vae.mu

    def forward(self, x: torch.Tensor):
        return self.mu(self.encoder(x))


class DecoderOnly48(nn.Module):
    def __init__(self, vae: VAE48):
        super().__init__()
        self.decoder = vae.decoder

    def forward(self, z: torch.Tensor):
        return self.decoder(z)


class Stage1WithExit1_48(nn.Module):
    """Layer-1 stem (48 -> 128 ReLU) + unsupervised Exit-1 linear head (128 -> 16)."""

    def __init__(self, layer0: nn.Linear, w_ee1: np.ndarray, b_ee1: np.ndarray):
        super().__init__()
        self.stem_fc = nn.Linear(layer0.in_features, layer0.out_features)
        self.stem_fc.load_state_dict(layer0.state_dict())
        self.relu = nn.ReLU()
        d_in, d_out = int(w_ee1.shape[0]), int(w_ee1.shape[1])
        self.ee1_head = nn.Linear(d_in, d_out)
        with torch.no_grad():
            self.ee1_head.weight.copy_(torch.from_numpy(w_ee1.T.astype(np.float32)))
            self.ee1_head.bias.copy_(torch.from_numpy(b_ee1.astype(np.float32)))

    def forward(self, x: torch.Tensor):
        h1 = self.relu(self.stem_fc(x))
        z1 = self.ee1_head(h1)
        return h1, z1


class EncoderTail48(nn.Module):
    """Layer-2 (128 -> 64 ReLU) + Layer-3 mu head (64 -> 48)."""

    def __init__(self, layer2: nn.Linear, mu_head: nn.Linear):
        super().__init__()
        self.fc2 = nn.Linear(layer2.in_features, layer2.out_features)
        self.fc2.load_state_dict(layer2.state_dict())
        self.relu = nn.ReLU()
        self.mu = nn.Linear(mu_head.in_features, mu_head.out_features)
        self.mu.load_state_dict(mu_head.state_dict())

    def forward(self, h1: torch.Tensor):
        return self.mu(self.relu(self.fc2(h1)))


class Discriminator48(nn.Module):
    def __init__(self, input_dim: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


def _param_l2_delta(state_a: Dict[str, torch.Tensor], state_b: Dict[str, torch.Tensor], prefix: str = "") -> float:
    sq = 0.0
    for k, va in state_a.items():
        if prefix and not k.startswith(prefix):
            continue
        vb = state_b[k]
        d = vb.detach().float() - va.detach().float()
        sq += float(d.square().sum().item())
    return math.sqrt(sq)


def _build_neutral_aug_views(
    z_data,
    prefix: str,
    n_thin_per_cap: int,
    n_view_per_cap: int,
    thin_scales: List[int],
    thin_win_size: int,
    view_sizes: List[int],
    rng: np.random.Generator,
    fmod,
) -> np.ndarray:
    """Strictly intra-capture, packet-type-agnostic multi-scale thinning & sub-window views."""
    pieces: List[np.ndarray] = []
    for cap_i in range(10):
        raw_c = z_data[f"{prefix}_raw_{cap_i}"]
        fl_c = z_data[f"{prefix}_flow_{cap_i}"]
        sk_c = z_data[f"{prefix}_sender_{cap_i}"]
        ts_c = z_data[f"{prefix}_ts_{cap_i}"]
        n_c = int(raw_c.shape[0])
        if n_c < 2:
            continue

        valid_scales = [s for s in thin_scales if s <= n_c]
        eff_win = thin_win_size if thin_win_size <= n_c else max(16, n_c // 2)
        if not valid_scales:
            valid_scales = [n_c]

        for _ in range(n_thin_per_cap):
            span = int(rng.choice(valid_scales))
            start = int(rng.integers(0, max(1, n_c - span + 1)))
            if span == eff_win:
                idx = np.arange(start, start + span, dtype=np.int64)
            else:
                idx = start + np.sort(rng.choice(span, min(eff_win, span), replace=False))
            xl, _, _ = fmod.window_features_v45_local(
                raw_c[idx],
                [bytes(fl_c[int(k)]) for k in idx],
                [bytes(sk_c[int(k)]) for k in idx],
                ts_c[idx],
            )
            pieces.append(xl)

        valid_views = [v for v in view_sizes if v <= n_c]
        if not valid_views:
            valid_views = [max(16, n_c // 2)]
        for _ in range(n_view_per_cap):
            vsz = int(rng.choice(valid_views))
            start = int(rng.integers(0, max(1, n_c - vsz + 1)))
            idx = np.arange(start, start + vsz, dtype=np.int64)
            xl, _, _ = fmod.window_features_v45_local(
                raw_c[idx],
                [bytes(fl_c[int(k)]) for k in idx],
                [bytes(sk_c[int(k)]) for k in idx],
                ts_c[idx],
            )
            pieces.append(xl)

    if not pieces:
        return np.empty((0, fmod.N_LOCAL_FEATURES_V45), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(pieces, axis=0), dtype=np.float32)


def run_train_ganvae48(
    prepare_dir: Path,
    out_dir: Path,
    seed: int = 104,
    aug_seed: int = 20261230,
    epochs: int = 60,
    patience: int = 10,
    min_epoch: int = 10,
    adv_start_epoch: int = 5,
    kl_warmup_epochs: int = 10,
    batch_size: int = 1024,
    lr_gen: float = 1e-3,
    lr_disc: float = 5e-4,
    beta_kl: float = 0.001,
    adv_weight: float = 0.01,
    min_active_dims: int = 32,
    ee1_ridge_alpha: float = 0.01,
    n_thin_train: int = 16,
    n_view_train: int = 8,
    n_thin_dev: int = 3,
    n_view_dev: int = 2,
    sim_alpha_emb: float = 0.10,
    sim_sigma_flow: str = "1.2",
    rec_edge_var_shrink: float = 0.90,
) -> dict:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    prepare_dir = Path(prepare_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out: {out_dir}")
    art_dir = out_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    mods = import_dual_v531_runtime()
    fmod = mods["features_v51"]

    prep = json.loads((prepare_dir / "PREPARE_SUMMARY.json").read_text(encoding="utf-8"))
    td_path = prepare_dir / prep["edge_train_dev_h6_rel_path"]
    if sha256_file(td_path) != prep["edge_train_dev_h6_sha256"]:
        raise AssertionError("PREPARE edge_train_dev_h6 SHA-256 mismatch")

    rng_aug = np.random.default_rng(int(aug_seed))
    thin_scales = [512, 768, 1024, 1536, 2048, 4096]
    view_sizes = [128, 256, 384, 512]
    with np.load(td_path, allow_pickle=False) as zd:
        x_tr_phys = zd["train_loc"].astype(np.float32).copy()
        x_dv_phys = zd["dev_loc"].astype(np.float32).copy()
        x_h6_fit_raw = zd["h6_fit_loc"].astype(np.float32).copy()
        x_h6_cal_raw = zd["h6_cal_loc"].astype(np.float32).copy()
        tr_ws = zd["train_ws"].astype(np.int32).copy()

        x_tr_aug = _build_neutral_aug_views(zd, "tr", n_thin_train, n_view_train, thin_scales, 512, view_sizes, rng_aug, fmod)
        x_dv_aug = _build_neutral_aug_views(zd, "dv", n_thin_dev, n_view_dev, thin_scales, 512, view_sizes, rng_aug, fmod)

    x_tr_all_raw = (
        np.ascontiguousarray(np.concatenate([x_tr_phys, x_tr_aug], axis=0), dtype=np.float32)
        if len(x_tr_aug) > 0 else np.ascontiguousarray(x_tr_phys, dtype=np.float32)
    )
    input_dim = int(fmod.N_LOCAL_FEATURES_V45)
    latent_dim = int(fmod.LATENT_DIM_V45)
    ee1_dim = int(fmod.EE1_DIM_V45)
    assert x_tr_all_raw.shape[1] == input_dim == 48

    # Train-only normalizer: median / max(q99 - q01, 1.0) on log1p(x_tr_all_raw)
    logged_tr = np.log1p(x_tr_all_raw.astype(np.float64))
    norm_center = np.median(logged_tr, axis=0).astype(np.float32)
    norm_scale = np.maximum(np.quantile(logged_tr, 0.99, axis=0) - np.quantile(logged_tr, 0.01, axis=0), 1.0).astype(np.float32)
    assert np.isfinite(norm_center).all() and np.isfinite(norm_scale).all() and np.all(norm_scale >= 1.0)

    def _norm(raw: np.ndarray) -> np.ndarray:
        return ((np.log1p(raw) - norm_center) / norm_scale).astype(np.float32)

    x_tr = _norm(x_tr_all_raw)
    x_tr_p = _norm(x_tr_phys)
    x_dv_p = _norm(x_dv_phys)
    x_dv_a = _norm(x_dv_aug) if len(x_dv_aug) > 0 else x_dv_p
    x_h6_fit = _norm(x_h6_fit_raw)
    x_h6_cal = _norm(x_h6_cal_raw)

    # Shrunk per-feature Edge variance on physical H1_train rows (V4.5a)
    raw_var_48 = np.var(x_tr_p.astype(np.float64), axis=0)
    mean_var_48 = max(float(np.mean(raw_var_48)), 1e-6)
    sh = float(rec_edge_var_shrink)
    var_edge_loc = np.maximum(sh * raw_var_48 + (1.0 - sh) * mean_var_48, 1e-6)

    # Deterministic GAN-VAE + Discriminator training
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    rng_tr = np.random.default_rng(int(seed))

    model = VAE48(input_dim=input_dim, latent_dim=latent_dim, lv_min=-10.0, lv_max=6.0)
    disc = Discriminator48(input_dim=input_dim)
    init_vae_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_disc_sd = {k: v.detach().cpu().clone() for k, v in disc.state_dict().items()}

    opt_g = torch.optim.Adam(model.parameters(), lr=float(lr_gen))
    opt_d = torch.optim.Adam(disc.parameters(), lr=float(lr_disc))
    bce = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(x_tr)

    def _eval_dev(x_arr: np.ndarray) -> Tuple[np.ndarray, float]:
        model.eval()
        mus = []
        sq_sum = 0.0
        with torch.inference_mode():
            for i in range(0, len(x_arr), 4096):
                tb = torch.from_numpy(x_arr[i : i + 4096])
                mu = model.mu(model.encoder(tb))
                rec = model.decoder(mu)
                sq_sum += float((rec - tb).square().sum().item())
                mus.append(mu.numpy())
        return np.concatenate(mus, axis=0), sq_sum / float(x_arr.size)

    best_obj = float("inf")
    best_epoch = -1
    best_vae_sd = None
    best_disc_sd = None
    stale = 0
    history = []

    bs = int(batch_size)
    for epoch in range(int(epochs)):
        model.train()
        disc.train()
        order = rng_tr.permutation(len(x_tr))
        adv_w = float(adv_weight) if epoch >= int(adv_start_epoch) else 0.0
        kl_w = float(beta_kl) * min(1.0, float(epoch + 1) / float(max(1, kl_warmup_epochs)))

        ep_rec = ep_kl = ep_adv = ep_disc = ep_gnorm = ep_dnorm = 0.0
        n_batches = 0
        for i in range(0, len(x_tr), bs):
            batch = xt[order[i : i + bs]]
            if adv_w > 0.0:
                for p in disc.parameters():
                    p.requires_grad_(True)
                with torch.no_grad():
                    fake_d, _, _ = model(batch)
                opt_d.zero_grad(set_to_none=True)
                dl = bce(disc(batch), torch.full((len(batch), 1), 0.9)) + bce(
                    disc(fake_d), torch.full((len(batch), 1), 0.1)
                )
                dl.backward()
                dn = float(torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0).item())
                opt_d.step()
                ep_disc += float(dl.item())
                ep_dnorm += dn
                for p in disc.parameters():
                    p.requires_grad_(False)

            opt_g.zero_grad(set_to_none=True)
            fake, mu, lv = model(batch)
            rec_loss = (fake - batch).square().sum(1).mean()
            kl_loss = (-0.5 * (1.0 + lv - mu.square() - lv.exp()).sum(1)).mean()
            loss = rec_loss + kl_w * kl_loss
            adv_val = 0.0
            if adv_w > 0.0:
                al = bce(disc(fake), torch.ones((len(batch), 1)))
                loss = loss + adv_w * al
                adv_val = float(al.item())
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite GAN-VAE loss at epoch {epoch + 1}")
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt_g.step()

            ep_rec += float(rec_loss.item())
            ep_kl += float(kl_loss.item())
            ep_adv += adv_val
            ep_gnorm += gn
            n_batches += 1

        mu_dv_p, dev_mse_p = _eval_dev(x_dv_p)
        _, dev_mse_a = _eval_dev(x_dv_a)
        mu_stds = np.std(mu_dv_p.astype(np.float64), axis=0)
        active_dims = int(np.sum(mu_stds > 1e-3))
        dev_obj = float(dev_mse_p + 0.5 * dev_mse_a)
        h_rec = {
            "epoch": epoch + 1,
            "adv_w": adv_w,
            "kl_w": kl_w,
            "train_rec_loss": ep_rec / max(1, n_batches),
            "train_kl_loss": ep_kl / max(1, n_batches),
            "train_adv_g_loss": ep_adv / max(1, n_batches),
            "train_disc_loss": ep_disc / max(1, n_batches),
            "gen_grad_norm_mean": ep_gnorm / max(1, n_batches),
            "disc_grad_norm_mean": ep_dnorm / max(1, n_batches),
            "dev_mse_phys": dev_mse_p,
            "dev_mse_aug": dev_mse_a,
            "dev_selection_obj": dev_obj,
            "dev_latent_active_dims": active_dims,
        }
        history.append(h_rec)

        if (epoch + 1) >= int(min_epoch) and adv_w > 0.0 and active_dims >= int(min_active_dims):
            if dev_obj < best_obj - 1e-7:
                best_obj = dev_obj
                best_epoch = epoch + 1
                stale = 0
                best_vae_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_disc_sd = {k: v.detach().cpu().clone() for k, v in disc.state_dict().items()}
            else:
                stale += 1
        if stale >= int(patience):
            break

    if best_vae_sd is None or best_disc_sd is None:
        raise RuntimeError(
            f"No valid GAN-VAE checkpoint selected (epochs={epochs}, min_epoch={min_epoch}, "
            f"adv_start={adv_start_epoch}, min_active_dims={min_active_dims})"
        )
    model.load_state_dict(best_vae_sd)
    disc.load_state_dict(best_disc_sd)
    model.eval()
    disc.eval()

    param_deltas = {
        "encoder_l2_delta": _param_l2_delta(init_vae_sd, best_vae_sd, "encoder.") + _param_l2_delta(init_vae_sd, best_vae_sd, "mu."),
        "decoder_l2_delta": _param_l2_delta(init_vae_sd, best_vae_sd, "decoder."),
        "discriminator_l2_delta": _param_l2_delta(init_disc_sd, best_disc_sd, ""),
        "disc_grad_norm_max_across_epochs": float(max(h["disc_grad_norm_mean"] for h in history)),
        "gen_grad_norm_max_across_epochs": float(max(h["gen_grad_norm_mean"] for h in history)),
    }
    assert param_deltas["encoder_l2_delta"] > 1e-3, "Encoder did not update"
    assert param_deltas["decoder_l2_delta"] > 1e-3, "Decoder did not update"
    assert param_deltas["discriminator_l2_delta"] > 1e-3, "Discriminator did not update"
    assert param_deltas["disc_grad_norm_max_across_epochs"] > 1e-4, "Discriminator gradient vanished"

    ckpt_path = out_dir / "best_ganvae48.pt"
    torch.save(
        {
            "model": best_vae_sd,
            "discriminator": best_disc_sd,
            "epoch": best_epoch,
            "seed": int(seed),
            "features": list(fmod.FEATURES_LOCAL_V45),
            "param_update_deltas": param_deltas,
        },
        ckpt_path,
    )
    write_json(out_dir / "train_history.json", {"epochs": history})

    # Fit unsupervised Exit-1 linear head (128 -> 16) via PCA target + closed-form ridge
    stem_layer0 = model.encoder[0]
    tail_mod = EncoderTail48(model.encoder[2], model.mu).eval()

    def _pt_stem_tail(x_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h1s, mus = [], []
        with torch.inference_mode():
            for i in range(0, len(x_arr), 4096):
                tb = torch.from_numpy(x_arr[i : i + 4096])
                h1 = torch.relu(stem_layer0(tb))
                mu = tail_mod(h1)
                h1s.append(h1.numpy())
                mus.append(mu.numpy())
        return np.concatenate(h1s, axis=0), np.concatenate(mus, axis=0)

    _, mu_h6_fit_pt = _pt_stem_tail(x_h6_fit)
    sc_48_tmp = StandardScaler().fit(mu_h6_fit_pt.astype(np.float64))
    h1_tr, mu_tr = _pt_stem_tail(x_tr)
    z_full_tr = sc_48_tmp.transform(mu_tr.astype(np.float64))
    z_center = np.mean(z_full_tr, axis=0)
    z_c = z_full_tr - z_center
    _, s_vals, vt = scipy.linalg.svd(z_c, full_matrices=False)
    v_top = vt[:ee1_dim].T
    var_explained = float(np.sum(s_vals[:ee1_dim] ** 2) / max(float(np.sum(s_vals ** 2)), 1e-12))
    y_target = z_c @ v_top

    h1_64 = h1_tr.astype(np.float64)
    h1_mean = np.mean(h1_64, axis=0)
    y_mean = np.mean(y_target, axis=0)
    hc = h1_64 - h1_mean
    yc = y_target - y_mean
    gram = hc.T @ hc + float(ee1_ridge_alpha) * float(len(hc)) * np.eye(128, dtype=np.float64)
    w_ee1 = scipy.linalg.solve(gram, hc.T @ yc, assume_a="pos")
    b_ee1 = y_mean - h1_mean @ w_ee1
    pred_tr = h1_64 @ w_ee1 + b_ee1
    ee1_r2 = float(1.0 - np.sum((y_target - pred_tr) ** 2) / max(float(np.sum(yc ** 2)), 1e-12))

    # Export 4 FP32 ONNX graphs (NO Discriminator ONNX!)
    enc_full_mod = EncoderMuOnly48(model).eval()
    dec_mod = DecoderOnly48(model).eval()
    s1_mod = Stage1WithExit1_48(stem_layer0, w_ee1, b_ee1).eval()

    exp_common = {"opset_version": 13, "do_constant_folding": True}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        exp_common["dynamo"] = False

    enc_onnx = art_dir / "vae_encoder_fp32.onnx"
    dec_onnx = art_dir / "decoder_fp32.onnx"
    s1_onnx = art_dir / "enc_stage1_exit1.onnx"
    tail_onnx = art_dir / "enc_tail.onnx"

    torch.onnx.export(
        enc_full_mod, torch.zeros((4, input_dim), dtype=torch.float32), str(enc_onnx),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, **exp_common,
    )
    torch.onnx.export(
        dec_mod, torch.zeros((4, latent_dim), dtype=torch.float32), str(dec_onnx),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, **exp_common,
    )
    torch.onnx.export(
        s1_mod, torch.zeros((4, input_dim), dtype=torch.float32), str(s1_onnx),
        input_names=["input"], output_names=["h1", "z1"],
        dynamic_axes={"input": {0: "batch"}, "h1": {0: "batch"}, "z1": {0: "batch"}}, **exp_common,
    )
    torch.onnx.export(
        tail_mod, torch.zeros((4, 128), dtype=torch.float32), str(tail_onnx),
        input_names=["h1"], output_names=["output"],
        dynamic_axes={"h1": {0: "batch"}, "output": {0: "batch"}}, **exp_common,
    )
    for p_ox in (enc_onnx, dec_onnx, s1_onnx, tail_onnx):
        onnx.checker.check_model(onnx.load_from_string(p_ox.read_bytes()))

    sess_full = make_ort_session(enc_onnx)
    sess_dec = make_ort_session(dec_onnx)
    sess_s1 = make_ort_session(s1_onnx)
    sess_tail = make_ort_session(tail_onnx)

    x_check = np.ascontiguousarray(np.concatenate([x_dv_p[: min(5000, len(x_dv_p))], x_h6_fit, x_h6_cal], axis=0), dtype=np.float32)
    with torch.inference_mode():
        t_chk = torch.from_numpy(x_check)
        mu_pt = enc_full_mod(t_chk).numpy()
        xhat_pt = dec_mod(torch.from_numpy(mu_pt)).numpy()
    mu_onnx = ort_run_batched(sess_full, x_check, "input", ["output"])[0]
    xhat_onnx = ort_run_batched(sess_dec, mu_onnx, "input", ["output"])[0]
    h1_onnx, z1_onnx = ort_run_batched(sess_s1, x_check, "input", ["h1", "z1"])
    mu_split_onnx = ort_run_batched(sess_tail, h1_onnx, "h1", ["output"])[0]

    assert mu_onnx.shape[1] == latent_dim and xhat_onnx.shape[1] == input_dim
    assert h1_onnx.shape[1] == 128 and z1_onnx.shape[1] == ee1_dim
    enc_pt_ort_max = float(np.max(np.abs(mu_pt.astype(np.float64) - mu_onnx.astype(np.float64))))
    dec_pt_ort_max = float(np.max(np.abs(xhat_pt.astype(np.float64) - xhat_onnx.astype(np.float64))))
    split_vs_full_max = float(np.max(np.abs(mu_onnx.astype(np.float64) - mu_split_onnx.astype(np.float64))))
    assert enc_pt_ort_max < 1e-5, f"Encoder PT vs ONNX diff too high: {enc_pt_ort_max}"
    assert dec_pt_ort_max < 1e-5, f"Decoder PT vs ONNX diff too high: {dec_pt_ort_max}"
    assert split_vs_full_max < 1e-5, f"Stage1+Tail vs Full diff too high: {split_vs_full_max}"

    # Save source_normalizer_v50.npz (with V4.5a var_edge_loc)
    norm_npz = art_dir / "source_normalizer_v50.npz"
    np.savez_compressed(
        norm_npz,
        norm_center=norm_center,
        norm_scale=norm_scale,
        var_edge_loc=var_edge_loc,
        features=np.asarray(fmod.FEATURES_LOCAL_V45, dtype="<U26"),
    )

    # Fit SimilarityMetricV50 strictly on physical H1_train Stage-1 z1(16D)
    _, z1_tr_p = ort_run_batched(sess_s1, x_tr_p, "input", ["h1", "z1"])
    z1_64 = z1_tr_p.astype(np.float64)
    m_emb = np.mean(z1_64, axis=0)
    zc = z1_64 - m_emb[None, :]
    cov_e = (zc.T @ zc) / float(len(zc))
    cov_e = 0.5 * (cov_e + cov_e.T)
    ev, Q = np.linalg.eigh(cov_e)
    idx_s = np.argsort(ev)[::-1]
    ev = np.maximum(ev[idx_s], 0.0)
    Q = Q[:, idx_s]
    lam_e = (1.0 - float(sim_alpha_emb)) * ev + float(sim_alpha_emb) * max(float(np.mean(ev)), 1e-6)
    W_emb = (Q / np.sqrt(lam_e)[None, :]).T

    if str(sim_sigma_flow).lower() == "auto":
        e_tr = (z1_64 - m_emb[None, :]) @ W_emb.T
        med_d2_list = []
        off = 0
        for wi, w in enumerate(tr_ws):
            w_i = int(w)
            if wi % 2 == 0 and w_i >= 8:
                ew = e_tr[off : off + w_i]
                if w_i > 128:
                    ew = ew[:: max(1, w_i // 128)]
                sq = np.sum(ew * ew, axis=1)
                d2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (ew @ ew.T))
                pos = d2[np.triu_indices(len(ew), k=1)]
                pos = pos[pos > 1e-8]
                if pos.size > 0:
                    med_d2_list.append(float(np.median(pos)))
            off += w_i
        sigma_flow = max(math.sqrt(float(np.median(med_d2_list))), 0.25) if med_d2_list else 1.2
    else:
        sigma_flow = float(sim_sigma_flow)

    sim_m = fmod.SimilarityMetricV50(m_emb=m_emb, W_emb=W_emb, sigma_flow=sigma_flow, lambda_disp=0.0, alpha_emb=float(sim_alpha_emb))
    sim_npz = art_dir / "sim_metric_v50.npz"
    sim_m.save_npz(sim_npz)

    art_hashes = {
        p.name: sha256_file(p)
        for p in (enc_onnx, dec_onnx, s1_onnx, tail_onnx, norm_npz, sim_npz)
    }
    summary = {
        "schema_version": "dual_v531_research_train_v1",
        "created_at_utc": utc_now_iso(),
        "prepare_slice_mode": prep["slice_mode"],
        "seed": int(seed),
        "aug_seed": int(aug_seed),
        "train_rows_phys": int(len(x_tr_phys)),
        "train_rows_aug": int(len(x_tr_aug)),
        "train_rows_total": int(len(x_tr_all_raw)),
        "dev_rows_phys": int(len(x_dv_phys)),
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history)),
        "best_dev_selection_obj": float(best_obj),
        "best_epoch_metrics": history[best_epoch - 1],
        "param_update_deltas": param_deltas,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "discriminator_exported_for_inference": False,
        "ee1_head": {"dim": ee1_dim, "pca_var_explained": var_explained, "ridge_r2_train": ee1_r2},
        "sim_metric": sim_m.to_dict(),
        "onnx_parity": {
            "n_rows_checked": int(len(x_check)),
            "encoder_pt_vs_onnx_max_abs_diff": enc_pt_ort_max,
            "decoder_pt_vs_onnx_max_abs_diff": dec_pt_ort_max,
            "stage1_tail_vs_full_max_abs_diff": split_vs_full_max,
            "parity_ok": True,
        },
        "artifact_hashes": art_hashes,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "TRAIN_SUMMARY.json", summary)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train 48D Edge-only GAN-VAE + Discriminator + export ONNX")
    ap.add_argument("--prepare-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=104)
    ap.add_argument("--aug-seed", type=int, default=20261230)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min-epoch", type=int, default=10)
    ap.add_argument("--adv-start-epoch", type=int, default=5)
    ap.add_argument("--kl-warmup-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr-gen", type=float, default=1e-3)
    ap.add_argument("--lr-disc", type=float, default=5e-4)
    ap.add_argument("--beta-kl", type=float, default=0.001)
    ap.add_argument("--adv-weight", type=float, default=0.01)
    ap.add_argument("--min-active-dims", type=int, default=32)
    ap.add_argument("--ee1-ridge-alpha", type=float, default=0.01)
    ap.add_argument("--n-thin-train", type=int, default=16)
    ap.add_argument("--n-view-train", type=int, default=8)
    ap.add_argument("--n-thin-dev", type=int, default=3)
    ap.add_argument("--n-view-dev", type=int, default=2)
    ap.add_argument("--sim-alpha-emb", type=float, default=0.10)
    ap.add_argument("--sim-sigma-flow", type=str, default="1.2")
    ap.add_argument("--rec-edge-var-shrink", type=float, default=0.90)
    args = ap.parse_args(argv)

    summary = run_train_ganvae48(
        prepare_dir=args.prepare_dir,
        out_dir=args.out,
        seed=args.seed,
        aug_seed=args.aug_seed,
        epochs=args.epochs,
        patience=args.patience,
        min_epoch=args.min_epoch,
        adv_start_epoch=args.adv_start_epoch,
        kl_warmup_epochs=args.kl_warmup_epochs,
        batch_size=args.batch_size,
        lr_gen=args.lr_gen,
        lr_disc=args.lr_disc,
        beta_kl=args.beta_kl,
        adv_weight=args.adv_weight,
        min_active_dims=args.min_active_dims,
        ee1_ridge_alpha=args.ee1_ridge_alpha,
        n_thin_train=args.n_thin_train,
        n_view_train=args.n_view_train,
        n_thin_dev=args.n_thin_dev,
        n_view_dev=args.n_view_dev,
        sim_alpha_emb=args.sim_alpha_emb,
        sim_sigma_flow=args.sim_sigma_flow,
        rec_edge_var_shrink=args.rec_edge_var_shrink,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
