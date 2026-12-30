# -*- coding: utf-8 -*-
"""Dual V5.1 1D Reconstruction Engine:
  - F3RecAT1DReference + F3RecAT1DEstimatorV51 (supporting Priority 1 w0_mode, Priority 2 EWMA & Student-t)
  - LatentSourceTracker + RecEBModel + TailMatchedMaxFusionV50
All defaults reproduce Dual V5.0.1 Clean bit-exact."""
import hashlib
import math
import struct
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import scipy.special

from .f3_engine_v51 import (
    INLIER_KERNELS,
    W0_MODES,
    W2_SUM_MIN_GUARD,
    W_SUM_MIN_GUARD,
    compute_robust_self_norm_weights,
    contraction_log_k,
    solve_calibrated_k,
    student_t_inlier_prob,
)


class LatentSourceTracker:
    """Strictly causal running F3-weighted mean tracker."""

    def __init__(self, mu_usrc_0: float, enabled: bool = True) -> None:
        self.mu_usrc_0 = float(mu_usrc_0)
        self.enabled = bool(enabled)
        self.reset()

    def reset(self) -> None:
        self.has_updated = False
        self.W = 0.0
        self.mean_u_src = float(self.mu_usrc_0)

    def update_after_score(
        self, u_src_sub: np.ndarray, weights_sub: Optional[np.ndarray], prior_W: float
    ) -> float:
        if (not self.enabled) or weights_sub is None or len(u_src_sub) == 0:
            return self.mean_u_src
        u = np.asarray(u_src_sub, dtype=np.float64).reshape(-1)
        w = np.asarray(weights_sub, dtype=np.float64).reshape(-1)
        w_sum = float(np.sum(w))
        if not self.has_updated:
            if prior_W > 0.0:
                self.W = float(prior_W)
                self.mean_u_src = float(self.mu_usrc_0)
            self.has_updated = True
        if w_sum > W_SUM_MIN_GUARD:
            u_w = float(np.dot(w / w_sum, u))
            if self.W == 0.0:
                self.W = w_sum
                self.mean_u_src = u_w
            else:
                W_new = self.W + w_sum
                self.mean_u_src = self.mean_u_src + (w_sum / W_new) * (u_w - self.mean_u_src)
                self.W = W_new
        if not math.isfinite(self.mean_u_src):
            raise ValueError("Non-finite LatentSourceTracker mean_u_src")
        return self.mean_u_src

    def export_state(self) -> dict:
        return {
            "enabled": bool(self.enabled), "has_updated": bool(self.has_updated),
            "W": float(self.W), "mean_u_src": float(self.mean_u_src),
        }

    def restore_state(self, state: dict) -> None:
        self.enabled = bool(state["enabled"])
        self.has_updated = bool(state["has_updated"])
        self.W = float(state["W"])
        self.mean_u_src = float(state["mean_u_src"])


class F3RecAT1DReference:
    """Edge-only 1D F3 Reference for log-normalized GAN-VAE Decoder reconstruction error."""

    def __init__(
        self, mu_0: float, var_0: float, tau_0: float, n_fit: float,
        var_floor: float, var_ceil: float, eps_rec: float, var_edge_feat: np.ndarray,
    ) -> None:
        self.mu_0 = float(mu_0)
        self.var_0 = max(float(var_0), 1e-6)
        self.sd_0 = math.sqrt(self.var_0)
        self.tau_0 = float(tau_0)
        if not math.isfinite(self.tau_0) or self.tau_0 <= 1.0:
            raise ValueError(f"Invalid 1D tau_0={self.tau_0}")
        self.n_fit = max(float(n_fit), 1.0)
        self.var_floor = max(float(var_floor), 1e-4)
        self.var_ceil = max(float(var_ceil), self.var_floor * 2.0)
        self.eps_rec = max(float(eps_rec), 1e-12)
        self.var_edge_feat = np.asarray(var_edge_feat, dtype=np.float64).reshape(-1).copy()
        self.k_orig = self.tau_0
        self.log_k_orig = math.log(self.k_orig)
        self.one_minus_inv_k_orig = 1.0 - 1.0 / self.k_orig
        self.k_cal, self.log_k_cal = solve_calibrated_k(1, self.tau_0)

    def compute_norm_err(self, xhat: np.ndarray, x: np.ndarray) -> np.ndarray:
        sq = (np.asarray(xhat, dtype=np.float64) - np.asarray(x, dtype=np.float64)) ** 2
        return np.mean(sq / self.var_edge_feat[None, :], axis=1)

    def transform_err(self, err: np.ndarray) -> np.ndarray:
        arr = np.asarray(err, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite reconstruction error")
        return np.log(np.maximum(0.0, arr) + self.eps_rec)

    def save_npz(self, path: Path) -> None:
        np.savez_compressed(
            Path(path),
            schema=np.asarray(["f3_rec_at_1d_ref_v50"]),
            mu_0=np.asarray([self.mu_0], dtype=np.float64),
            var_0=np.asarray([self.var_0], dtype=np.float64),
            tau_0=np.asarray([self.tau_0], dtype=np.float64),
            n_fit=np.asarray([self.n_fit], dtype=np.float64),
            var_floor=np.asarray([self.var_floor], dtype=np.float64),
            var_ceil=np.asarray([self.var_ceil], dtype=np.float64),
            eps_rec=np.asarray([self.eps_rec], dtype=np.float64),
            var_edge_feat=np.ascontiguousarray(self.var_edge_feat, dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "F3RecAT1DReference":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                mu_0=float(z["mu_0"].reshape(-1)[0]), var_0=float(z["var_0"].reshape(-1)[0]),
                tau_0=float(z["tau_0"].reshape(-1)[0]), n_fit=float(z["n_fit"].reshape(-1)[0]),
                var_floor=float(z["var_floor"].reshape(-1)[0]), var_ceil=float(z["var_ceil"].reshape(-1)[0]),
                eps_rec=float(z["eps_rec"].reshape(-1)[0]), var_edge_feat=z["var_edge_feat"].astype(np.float64).copy(),
            )


class F3RecAT1DEstimatorV51:
    """Deadlock-free 1D F3 online estimator for Dual V5.1 (defaults = exact V5.0.1 behavior)."""

    def __init__(
        self,
        ref: F3RecAT1DReference,
        enabled: bool = True,
        w0_mode: str = "uniform",
        w0_temp_t0: float = 1.0,
        w0_warmup_windows: int = 3,
        forgetting_gamma: float = 1.0,
        inlier_kernel: str = "gaussian",
        student_t_df: float = 8.0,
    ) -> None:
        if w0_mode not in W0_MODES:
            raise ValueError(f"Unsupported w0_mode: {w0_mode}")
        if inlier_kernel not in INLIER_KERNELS:
            raise ValueError(f"Unsupported inlier_kernel: {inlier_kernel}")
        if not (0.0 < float(forgetting_gamma) <= 1.0):
            raise ValueError(f"Invalid forgetting_gamma={forgetting_gamma}")
        self.ref = ref
        self.enabled = bool(enabled)
        self.w0_mode = str(w0_mode)
        self.w0_temp_t0 = max(float(w0_temp_t0), 1e-3)
        self.w0_warmup_windows = max(1, int(w0_warmup_windows))
        self.forgetting_gamma = float(forgetting_gamma)
        self.inlier_kernel = str(inlier_kernel)
        self.student_t_df = max(float(student_t_df), 1.0)
        self.reset()

    def reset(self) -> None:
        self.has_updated = False
        self.warmup_steps_done = 0
        self.W = 0.0; self.W2 = 0.0; self.M = 0.0; self.mean = 0.0; self.S = 0.0
        self.mu_score = float(self.ref.mu_0)
        self.var_score = float(np.clip(self.ref.var_0, self.ref.var_floor, self.ref.var_ceil))
        self.sd_score = math.sqrt(self.var_score)
        self.n_eff = float(self.ref.n_fit)
        self.lam = 0.0
        self.source_prior_r = 0.0; self.source_prior_W = 0.0; self.source_prior_W2 = 0.0
        self.last_w_sum = 0.0; self.last_p_mean = 1.0

    def clone(self) -> "F3RecAT1DEstimatorV51":
        c = F3RecAT1DEstimatorV51(
            self.ref, enabled=self.enabled, w0_mode=self.w0_mode, w0_temp_t0=self.w0_temp_t0,
            w0_warmup_windows=self.w0_warmup_windows, forgetting_gamma=self.forgetting_gamma,
            inlier_kernel=self.inlier_kernel, student_t_df=self.student_t_df,
        )
        c.restore_state(self.export_state())
        return c

    def is_in_warmup(self) -> bool:
        return self.w0_mode == "delayed_commit" and (self.warmup_steps_done < self.w0_warmup_windows)

    def score_u(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        z_f3 = (u_arr - self.mu_score) / self.sd_score
        d2 = z_f3 * z_f3
        z_src = (u_arr - self.ref.mu_0) / self.ref.sd_0
        if not (np.isfinite(z_f3).all() and np.isfinite(d2).all() and np.isfinite(z_src).all()):
            raise ValueError("Non-finite score in F3RecAT1DEstimatorV51")
        return u_arr, z_f3, d2, z_src

    def f3_inlier_prob(self, d2: np.ndarray) -> np.ndarray:
        ds = np.maximum(0.0, np.asarray(d2, dtype=np.float64).reshape(-1))
        if (not self.has_updated) or (self.M <= 1e-12):
            logits = 0.5 * (self.ref.log_k_orig - ds * self.ref.one_minus_inv_k_orig)
            return scipy.special.expit(logits)
        _, log_k_t = contraction_log_k(self.M, self.ref.log_k_orig, self.ref.log_k_cal)
        if self.inlier_kernel == "student_t":
            return student_t_inlier_prob(ds, 1, log_k_t, self.student_t_df)
        logits = 0.5 * (log_k_t - ds * (1.0 - math.exp(-log_k_t)))
        return scipy.special.expit(logits)

    def _merge_1d(self, w_sum: float, w2_sum: float, mu_w: float, S_w: float) -> None:
        if w_sum <= W_SUM_MIN_GUARD or w2_sum <= W2_SUM_MIN_GUARD:
            return
        if self.W == 0.0:
            self.W = w_sum; self.W2 = w2_sum; self.mean = float(mu_w); self.S = max(0.0, float(S_w))
        else:
            if self.forgetting_gamma < 1.0:
                g_eff = self.forgetting_gamma ** min(float(w_sum), 1.0)
                self.W *= g_eff; self.W2 *= (g_eff * g_eff); self.S *= g_eff
            if self.W <= W_SUM_MIN_GUARD or self.W2 <= W2_SUM_MIN_GUARD:
                self.W = w_sum; self.W2 = w2_sum; self.mean = float(mu_w); self.S = max(0.0, float(S_w))
            else:
                W_new = self.W + w_sum; delta = float(mu_w) - self.mean; ratio = w_sum / W_new
                self.mean = self.mean + ratio * delta
                self.S = max(0.0, self.S + max(0.0, float(S_w)) + (self.W * ratio) * delta * delta)
                self.W = W_new; self.W2 = self.W2 + w2_sum
        self.M = self.M + w_sum
        n_eff = (self.W * self.W) / self.W2
        lam = 1.0 / (1.0 + n_eff)
        var_emp = max(self.S / self.W, 0.0)
        var_reg = float(np.clip((1.0 - lam) * var_emp + lam * max(var_emp, self.ref.var_floor), self.ref.var_floor, self.ref.var_ceil))
        self.mu_score = float(self.mean); self.var_score = var_reg; self.sd_score = math.sqrt(var_reg)
        self.n_eff = float(n_eff); self.lam = float(lam)

    def update_after_score(
        self, u: np.ndarray, d2: np.ndarray, external_gate: Optional[np.ndarray] = None
    ) -> Tuple[dict, Optional[np.ndarray]]:
        if (not self.enabled) or len(u) == 0:
            return self.diagnostics(), None
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        d2_arr = np.maximum(0.0, np.asarray(d2, dtype=np.float64).reshape(-1))
        n_w = int(u_arr.shape[0])

        if not self.has_updated:
            p_edge = self.f3_inlier_prob(d2_arr)
            self.last_p_mean = float(np.mean(p_edge))
            if self.w0_mode == "uniform":
                w = np.full(n_w, 1.0 / float(n_w), dtype=np.float64)
                r = float(np.mean(p_edge))
                self.source_prior_r = r
                if r > 0.0:
                    W_p = r * (self.ref.n_fit / float(n_w)); W2_p = (W_p * W_p) / self.ref.n_fit
                    self.source_prior_W = W_p; self.source_prior_W2 = W2_p
                    self.W = W_p; self.W2 = W2_p; self.mean = float(self.ref.mu_0); self.S = W_p * self.ref.var_0
                self.has_updated = True
                self.warmup_steps_done += 1
            elif self.w0_mode == "edge_gated":
                w = p_edge / float(n_w)
                if float(np.sum(w)) > W_SUM_MIN_GUARD:
                    r = float(np.mean(p_edge))
                    self.source_prior_r = r
                    if r > 0.0:
                        W_p = r * (self.ref.n_fit / float(n_w)); W2_p = (W_p * W_p) / self.ref.n_fit
                        self.source_prior_W = W_p; self.source_prior_W2 = W2_p
                        self.W = W_p; self.W2 = W2_p; self.mean = float(self.ref.mu_0); self.S = W_p * self.ref.var_0
                    self.has_updated = True
                    self.warmup_steps_done += 1
            else:
                w = compute_robust_self_norm_weights(u_arr[:, None], d2_arr, 1, self.w0_temp_t0)
                r = float(np.dot(w, p_edge))
                self.source_prior_r = r
                if r > 0.0:
                    W_p = r * (self.ref.n_fit / float(n_w)); W2_p = (W_p * W_p) / self.ref.n_fit
                    self.source_prior_W = W_p; self.source_prior_W2 = W2_p
                    self.W = W_p; self.W2 = W2_p; self.mean = float(self.ref.mu_0); self.S = W_p * self.ref.var_0
                self.has_updated = True
                self.warmup_steps_done += 1
        elif self.is_in_warmup():
            p_rec = self.f3_inlier_prob(d2_arr)
            self.last_p_mean = float(np.mean(p_rec))
            w = compute_robust_self_norm_weights(u_arr[:, None], d2_arr, 1, self.w0_temp_t0)
            self.warmup_steps_done += 1
        else:
            p_rec = self.f3_inlier_prob(d2_arr)
            self.last_p_mean = float(np.mean(p_rec))
            if external_gate is not None:
                g = np.clip(np.asarray(external_gate, dtype=np.float64).reshape(-1), 0.0, 1.0)
                if g.shape != (n_w,) or not np.isfinite(g).all():
                    raise ValueError("Invalid external_gate passed to F3RecAT1DEstimatorV51")
                p_eff = p_rec * g
            else:
                p_eff = p_rec
            w = p_eff / float(n_w)

        w_sum = float(np.sum(w))
        w2_sum = float(np.sum(w * w))
        self.last_w_sum = w_sum
        if w_sum > W_SUM_MIN_GUARD and w2_sum > W2_SUM_MIN_GUARD:
            alpha = w / w_sum
            mu_w = float(np.dot(alpha, u_arr))
            diff = u_arr - mu_w
            S_w = float(np.sum(w * diff * diff))
            self._merge_1d(w_sum, w2_sum, mu_w, S_w)

        if not (math.isfinite(self.mu_score) and math.isfinite(self.sd_score) and self.sd_score > 0.0):
            raise ValueError("Non-finite state in F3RecAT1DEstimatorV51")
        return self.diagnostics(), w.copy()

    def diagnostics(self) -> dict:
        return {
            "enabled": bool(self.enabled), "has_updated": bool(self.has_updated),
            "warmup_steps_done": int(self.warmup_steps_done),
            "W": float(self.W), "M": float(self.M), "n_eff": float(self.n_eff),
            "mu_score": float(self.mu_score), "sd_score": float(self.sd_score),
            "last_w_sum": float(self.last_w_sum), "last_p_mean": float(self.last_p_mean),
        }

    def export_state(self) -> dict:
        return {
            "enabled": bool(self.enabled), "has_updated": bool(self.has_updated),
            "w0_mode": str(self.w0_mode), "w0_temp_t0": float(self.w0_temp_t0),
            "w0_warmup_windows": int(self.w0_warmup_windows), "warmup_steps_done": int(self.warmup_steps_done),
            "forgetting_gamma": float(self.forgetting_gamma),
            "inlier_kernel": str(self.inlier_kernel), "student_t_df": float(self.student_t_df),
            "W": float(self.W), "W2": float(self.W2), "M": float(self.M),
            "mean": float(self.mean), "S": float(self.S),
            "mu_score": float(self.mu_score), "var_score": float(self.var_score), "sd_score": float(self.sd_score),
            "n_eff": float(self.n_eff), "lam": float(self.lam),
            "source_prior_r": float(self.source_prior_r),
            "source_prior_W": float(self.source_prior_W), "source_prior_W2": float(self.source_prior_W2),
            "last_w_sum": float(self.last_w_sum), "last_p_mean": float(self.last_p_mean),
        }

    def restore_state(self, state: dict) -> None:
        if bool(state["enabled"]) != self.enabled:
            raise ValueError("F3RecAT1DEstimatorV51 enabled mismatch")
        self.w0_mode = str(state.get("w0_mode", self.w0_mode))
        self.w0_temp_t0 = float(state.get("w0_temp_t0", self.w0_temp_t0))
        self.w0_warmup_windows = int(state.get("w0_warmup_windows", self.w0_warmup_windows))
        self.warmup_steps_done = int(state.get("warmup_steps_done", 0))
        self.forgetting_gamma = float(state.get("forgetting_gamma", self.forgetting_gamma))
        self.inlier_kernel = str(state.get("inlier_kernel", self.inlier_kernel))
        self.student_t_df = float(state.get("student_t_df", self.student_t_df))
        for k in (
            "has_updated", "W", "W2", "M", "mean", "S",
            "mu_score", "var_score", "sd_score", "n_eff", "lam",
            "source_prior_r", "source_prior_W", "source_prior_W2",
            "last_w_sum", "last_p_mean",
        ):
            setattr(self, k, bool(state[k]) if k == "has_updated" else float(state[k]))


def hash_f3_rec_state(est: F3RecAT1DEstimatorV51) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<??i", bool(est.enabled), bool(est.has_updated), int(est.warmup_steps_done)))
    for s in (
        est.W, est.W2, est.M, est.mean, est.S, est.mu_score, est.var_score, est.sd_score,
        est.n_eff, est.lam, est.source_prior_r, est.source_prior_W, est.source_prior_W2,
        est.last_w_sum, est.last_p_mean, est.forgetting_gamma,
    ):
        h.update(struct.pack("<d", float(s)))
    return h.hexdigest()


class RecEBModel:
    """1D Source-Compatibility Empirical-Bayes shrinkage for two-sided packet reconstruction error."""

    def __init__(self, c0, s_up, ell: float, alpha_eb: float, mu_zsrc_0: float, sd_zsrc_0: float) -> None:
        self.c0 = np.asarray(c0, dtype=np.float64).reshape(3).copy()
        self.s_up = np.maximum(np.asarray(s_up, dtype=np.float64).reshape(3), 1e-4).copy()
        self.ell = max(float(ell), 1e-3)
        self.alpha_eb = max(float(alpha_eb), 0.0)
        self.mu_zsrc_0 = float(mu_zsrc_0)
        self.sd_zsrc_0 = max(float(sd_zsrc_0), 1e-6)

    def save_npz(self, path: Path) -> None:
        np.savez_compressed(
            Path(path), schema=np.asarray(["rec_eb_v50"]),
            c0=self.c0, s_up=self.s_up,
            ell=np.asarray([self.ell], dtype=np.float64), alpha_eb=np.asarray([self.alpha_eb], dtype=np.float64),
            mu_zsrc_0=np.asarray([self.mu_zsrc_0], dtype=np.float64), sd_zsrc_0=np.asarray([self.sd_zsrc_0], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "RecEBModel":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                c0=z["c0"], s_up=z["s_up"], ell=float(z["ell"].reshape(-1)[0]),
                alpha_eb=float(z["alpha_eb"].reshape(-1)[0]),
                mu_zsrc_0=float(z["mu_zsrc_0"].reshape(-1)[0]), sd_zsrc_0=float(z["sd_zsrc_0"].reshape(-1)[0]),
            )


class TailMatchedMaxFusionV50:
    """Edge-calibrated upper-tail exceedance-ratio max fusion."""

    def __init__(self, view_names: Sequence[str], med, tail_span, tau_dual: float) -> None:
        self.view_names = tuple(str(v) for v in view_names)
        self.n_views = len(self.view_names)
        self.med = np.asarray(med, dtype=np.float64).reshape(self.n_views).copy()
        self.tail_span = np.maximum(np.asarray(tail_span, dtype=np.float64).reshape(self.n_views), 1e-4).copy()
        self.tau_dual = float(tau_dual)

    def score_from_raw(self, raw_list: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        r_mat = np.column_stack([
            np.maximum(0.0, (np.asarray(raw_list[j], dtype=np.float64) - float(self.med[j])) / float(self.tail_span[j]))
            for j in range(self.n_views)
        ])
        return np.max(r_mat, axis=1), r_mat

    def save_npz(self, path: Path) -> None:
        np.savez_compressed(
            Path(path),
            kind=np.asarray(["tail_matched_max_fusion_v50"]),
            view_names=np.asarray(list(self.view_names)),
            med=self.med, tail_span=self.tail_span,
            tau_dual=np.asarray([self.tau_dual], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "TailMatchedMaxFusionV50":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                view_names=[str(x) for x in z["view_names"]],
                med=z["med"], tail_span=z["tail_span"],
                tau_dual=float(z["tau_dual"].reshape(-1)[0]),
            )

    def to_dict(self) -> dict:
        return {
            "kind": "tail_matched_max_fusion_v50", "view_names": list(self.view_names),
            "med": self.med.tolist(), "tail_span": self.tail_span.tolist(), "tau_dual": self.tau_dual,
        }
