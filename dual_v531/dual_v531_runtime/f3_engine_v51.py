# -*- coding: utf-8 -*-
"""Dual V5.1 dimension-generic F3 online estimator with:
  - Priority 1: w0_mode in ('uniform', 'edge_gated', 'robust_self_norm', 'delayed_commit')
  - Priority 2A: Inlier-mass-proportional exponential forgetting (forgetting_gamma in (0, 1])
  - Priority 2B: Heavy-tailed Student-t inlier kernel (inlier_kernel in ('gaussian', 'student_t'))
  - Lightweight parallel ShortTermTrackerV51 (fast EWMA + symmetric KL divergence)
  - Priority 4: EmpiricalBayesTrustV51 (causal log-Bayes-factor Edge vs Target soft-min mixture)
All defaults reproduce Dual V5.0.1 Clean bit-exact."""
import hashlib
import math
import struct
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.special

RIDGE: float = 1e-10
W_SUM_MIN_GUARD: float = 1e-12
W2_SUM_MIN_GUARD: float = 1e-20
W0_MODES = ("uniform", "edge_gated", "robust_self_norm", "delayed_commit")
INLIER_KERNELS = ("gaussian", "student_t")


def solve_calibrated_k(d: int, tau_0: float) -> Tuple[float, float]:
    if d <= 0 or not math.isfinite(tau_0) or tau_0 <= float(d):
        raise ValueError(f"Invalid d={d}, tau_0={tau_0}")
    hi = max(100.0, 2.0 * tau_0 / float(d))
    f = lambda u: float(d) * u / (1.0 - math.exp(-u)) - tau_0
    log_k = float(scipy.optimize.brentq(f, 1e-12, hi, xtol=1e-15, rtol=1e-15))
    k = math.exp(log_k)
    res = abs(float(d) * log_k / (1.0 - 1.0 / k) - tau_0)
    if not (math.isfinite(k) and k > 1.0 and res < 1e-10):
        raise ValueError(f"Calibrated k solve failed: log_k={log_k}, k={k}, res={res}")
    return k, log_k


def contraction_log_k(M: float, log_k_orig: float, log_k_cal: float) -> Tuple[float, float]:
    if not (math.isfinite(M) and M > 0.0):
        raise ValueError(f"Invalid accumulated target window mass M={M}")
    u = 1.0 / M
    log_k_t = log_k_orig + u * (log_k_cal - log_k_orig)
    if not (math.isfinite(log_k_t) and log_k_t > 0.0):
        raise ValueError(f"Invalid contracted log_k_t={log_k_t} for M={M}")
    return u, log_k_t


def student_t_inlier_prob(ds: np.ndarray, d: int, log_k_t: float, df: float) -> np.ndarray:
    """Heavy-tailed Student-t inlier kernel calibrated to equal 0.5 at the exact Gaussian midpoint d_mid^2."""
    d_mid = (float(d) * log_k_t) / max(1.0 - math.exp(-log_k_t), 1e-12)
    nu = max(float(df), 1.0)
    scale_c = (2.0 ** (2.0 / (nu + 1.0))) - 1.0
    ratio = np.maximum(0.0, ds) / max(d_mid, 1e-12)
    p = (1.0 + scale_c * ratio) ** (-0.5 * (nu + 1.0))
    return np.clip(p, 0.0, 1.0)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.maximum(0.0, np.asarray(weights, dtype=np.float64).reshape(-1))
    if v.size == 0:
        return 0.0
    if v.size == 1 or float(np.sum(w)) <= 0.0:
        return float(np.median(v))
    idx = np.argsort(v)
    vs = v[idx]
    ws = w[idx]
    cdf = np.cumsum(ws) / float(np.sum(ws))
    pos = int(np.searchsorted(cdf, 0.5))
    if pos >= v.size:
        pos = v.size - 1
    return float(vs[pos])


def compute_robust_self_norm_weights(
    arr: np.ndarray, d_sq: np.ndarray, d: int, temp_t0: float
) -> np.ndarray:
    """Self-normalized temperature-scaled Edge weights + 2-step weighted Student-t/MAD IRLS.
    Subtracting min(d_sq) cancels shared benign domain offset while downweighting mixed outliers."""
    n_w = int(arr.shape[0])
    if n_w <= 1:
        return np.full(max(n_w, 0), 1.0 / float(max(n_w, 1)), dtype=np.float64)
    ds = np.maximum(0.0, np.asarray(d_sq, dtype=np.float64).reshape(-1))
    d_tilde = ds - float(np.min(ds))
    denom = max(2.0 * float(temp_t0) * float(max(d, 1)), 1e-6)
    u = np.exp(-np.clip(d_tilde / denom, 0.0, 500.0))
    us = float(np.sum(u))
    if not (math.isfinite(us) and us > W_SUM_MIN_GUARD):
        return np.full(n_w, 1.0 / float(n_w), dtype=np.float64)
    u = u / us

    # 2 unsupervised IRLS steps against weighted median/MAD inside the window
    for _ in range(2):
        mu_h = u @ arr
        diff = arr - mu_h
        r2 = np.sum(diff * diff, axis=1)
        m_r = weighted_median(r2, u)
        s_r = max(weighted_median(np.abs(r2 - m_r), u), 1e-6)
        excess = np.maximum(0.0, r2 - m_r) / (3.0 * s_r)
        u_new = u / (1.0 + excess * excess)
        un = float(np.sum(u_new))
        if not (math.isfinite(un) and un > W_SUM_MIN_GUARD):
            break
        u = u_new / un
    return u


def standardized_residual_and_maha(
    x: np.ndarray, mean: np.ndarray, L: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError(f"Expected non-empty 2D x, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values in x")
    diff = (x - mean).T
    y = scipy.linalg.solve_triangular(L, diff, lower=True, check_finite=True)
    d_sq = np.einsum("ji,ji->i", y, y)
    if not np.isfinite(d_sq).all() or np.any(d_sq < 0.0):
        raise ValueError("Invalid squared Mahalanobis distance")
    return np.ascontiguousarray(y.T, dtype=np.float64), d_sq


def mahalanobis_sq_cholesky(x: np.ndarray, mean: np.ndarray, L: np.ndarray) -> np.ndarray:
    _, d_sq = standardized_residual_and_maha(x, mean, L)
    return d_sq


def gaussian_log_density_unnorm(x: np.ndarray, mean: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Exact log-density up to shared -0.5*d*log(2*pi) constant: -0.5*(d^2 + 2*sum(log(diag(L))))."""
    d_sq = mahalanobis_sq_cholesky(x, mean, L)
    log_det = 2.0 * float(np.sum(np.log(np.maximum(np.diag(L), 1e-12))))
    return -0.5 * (d_sq + log_det)


def regularize_covariance(
    S: np.ndarray,
    W: float,
    W2: float,
    d: int,
    ridge: float = RIDGE,
    eig_floor: float = 0.0,
    lam_min: float = 0.0,
) -> Tuple[np.ndarray, float, float, float]:
    if not (math.isfinite(W) and math.isfinite(W2) and W > 0.0 and W2 > 0.0):
        raise ValueError(f"Invalid weights W={W}, W2={W2}")
    n_eff = (W * W) / W2
    lam = max(float(d) / (float(d) + n_eff), max(0.0, min(0.95, float(lam_min))))
    cov_emp = 0.5 * ((S / W) + (S / W).T)
    tr_d = float(np.trace(cov_emp)) / float(d)
    if not (math.isfinite(tr_d) and tr_d >= 0.0):
        raise ValueError(f"Invalid trace/d={tr_d}")
    ef = max(0.0, float(eig_floor))
    iso_target = max(tr_d, ef)
    cov_reg = (1.0 - lam) * cov_emp + (lam * iso_target + ridge) * np.eye(d, dtype=np.float64)
    cov_reg = 0.5 * (cov_reg + cov_reg.T)
    if ef > 0.0:
        ev, U = np.linalg.eigh(cov_reg)
        ev_c = np.maximum(ev, ef)
        cov_reg = (U * ev_c[None, :]) @ U.T
        cov_reg = 0.5 * (cov_reg + cov_reg.T)
    return cov_reg, n_eff, lam, tr_d


class GenericEdgeReference:
    """Dimension-generic Edge-only reference with regularized whitening & eig_floor."""

    def __init__(
        self,
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
        m0: np.ndarray,
        cov: np.ndarray,
        precision: np.ndarray,
        tau_0: float,
        n_fit: float,
        W_reg: Optional[np.ndarray] = None,
        alpha_whiten: float = 0.0,
        eig_floor: float = 0.0,
    ) -> None:
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float64).copy()
        self.scaler_scale = np.asarray(scaler_scale, dtype=np.float64).copy()
        self.m0 = np.asarray(m0, dtype=np.float64).copy()
        self.cov = np.asarray(cov, dtype=np.float64).copy()
        self.precision = np.asarray(precision, dtype=np.float64).copy()
        self.tau_0 = float(tau_0)
        self.n_fit = float(n_fit)
        self.alpha_whiten = float(alpha_whiten)
        self.eig_floor = max(0.0, float(eig_floor))

        d = int(self.m0.shape[0])
        if d <= 0:
            raise ValueError(f"Invalid dim {d}")
        if self.scaler_mean.shape != (d,) or self.scaler_scale.shape != (d,):
            raise ValueError("scaler shape mismatch")
        if self.cov.shape != (d, d) or self.precision.shape != (d, d):
            raise ValueError("cov/precision shape mismatch")
        if not (self.scaler_scale > 0.0).all():
            raise ValueError("scaler_scale must be strictly positive")
        if not math.isfinite(self.tau_0) or self.tau_0 <= float(d):
            raise ValueError(f"Invalid tau_0={self.tau_0} for d={d}")

        if W_reg is not None:
            self.W_reg = np.ascontiguousarray(W_reg, dtype=np.float64).copy()
            if self.W_reg.shape != (d, d) or (not np.isfinite(self.W_reg).all()):
                raise ValueError(f"Invalid W_reg shape {self.W_reg.shape} for d={d}")
            self.has_whitening = True
        else:
            self.W_reg = np.eye(d, dtype=np.float64)
            self.has_whitening = False

        self.d = d
        self.cov_sym = 0.5 * (self.cov + self.cov.T)
        self.L_edge = scipy.linalg.cholesky(self.cov_sym, lower=True, check_finite=True)
        self.trace_edge_over_d = float(np.trace(self.cov_sym)) / float(d)
        self.k_orig = self.tau_0 / float(d)
        self.log_k_orig = math.log(self.k_orig)
        self.one_minus_inv_k_orig = 1.0 - 1.0 / self.k_orig
        self.k_cal, self.log_k_cal = solve_calibrated_k(d, self.tau_0)

    def standardize(self, mu: np.ndarray) -> np.ndarray:
        arr = np.asarray(mu, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.d:
            raise ValueError(f"Expected shape (N, {self.d}), got {arr.shape}")
        z = (arr - self.scaler_mean) / self.scaler_scale
        if self.has_whitening:
            z = z @ self.W_reg.T
        if not np.isfinite(z).all():
            raise ValueError("Non-finite values in standardized/whitened vector z")
        return z

    def save_npz(self, path: Path) -> None:
        np.savez_compressed(
            Path(path),
            scaler_mean=np.ascontiguousarray(self.scaler_mean, dtype=np.float64),
            scaler_scale=np.ascontiguousarray(self.scaler_scale, dtype=np.float64),
            m0=np.ascontiguousarray(self.m0, dtype=np.float64),
            cov=np.ascontiguousarray(self.cov_sym, dtype=np.float64),
            precision=np.ascontiguousarray(self.precision, dtype=np.float64),
            tau_0=np.asarray([self.tau_0], dtype=np.float64),
            n_fit=np.asarray([self.n_fit], dtype=np.float64),
            W_reg=np.ascontiguousarray(self.W_reg, dtype=np.float64),
            has_whitening=np.asarray([1 if self.has_whitening else 0], dtype=np.int8),
            alpha_whiten=np.asarray([self.alpha_whiten], dtype=np.float64),
            eig_floor=np.asarray([self.eig_floor], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "GenericEdgeReference":
        with np.load(Path(path), allow_pickle=False) as z:
            has_w = bool(int(z["has_whitening"].reshape(-1)[0])) if "has_whitening" in z.files else False
            W_reg = z["W_reg"].astype(np.float64).copy() if (has_w and "W_reg" in z.files) else None
            aw = float(z["alpha_whiten"].reshape(-1)[0]) if "alpha_whiten" in z.files else 0.0
            ef = float(z["eig_floor"].reshape(-1)[0]) if "eig_floor" in z.files else 0.0
            return cls(
                scaler_mean=z["scaler_mean"], scaler_scale=z["scaler_scale"],
                m0=z["m0"], cov=z["cov"], precision=z["precision"],
                tau_0=float(z["tau_0"].reshape(-1)[0]), n_fit=float(z["n_fit"].reshape(-1)[0]),
                W_reg=W_reg, alpha_whiten=aw, eig_floor=ef,
            )


class GenericF3EstimatorV51:
    """Dimension-generic F3 online estimator for Dual V5.1 (defaults = exact V5.0.1 behavior)."""

    def __init__(
        self,
        mode: str,
        ref: GenericEdgeReference,
        eig_floor_override: Optional[float] = None,
        lam_min: float = 0.0,
        w0_mode: str = "uniform",
        w0_temp_t0: float = 1.0,
        w0_warmup_windows: int = 3,
        forgetting_gamma: float = 1.0,
        inlier_kernel: str = "gaussian",
        student_t_df: float = 8.0,
    ) -> None:
        if mode not in ("F3", "B1"):
            raise ValueError(f"Unsupported mode: {mode}")
        if w0_mode not in W0_MODES:
            raise ValueError(f"Unsupported w0_mode: {w0_mode}")
        if inlier_kernel not in INLIER_KERNELS:
            raise ValueError(f"Unsupported inlier_kernel: {inlier_kernel}")
        if not (0.0 < float(forgetting_gamma) <= 1.0):
            raise ValueError(f"Invalid forgetting_gamma={forgetting_gamma}")
        self.mode = mode
        self.ref = ref
        self.d = ref.d
        self.eig_floor = max(0.0, float(ref.eig_floor if eig_floor_override is None else eig_floor_override))
        self.lam_min = max(0.0, min(0.95, float(lam_min)))
        self.w0_mode = str(w0_mode)
        self.w0_temp_t0 = max(float(w0_temp_t0), 1e-3)
        self.w0_warmup_windows = max(1, int(w0_warmup_windows))
        self.forgetting_gamma = float(forgetting_gamma)
        self.inlier_kernel = str(inlier_kernel)
        self.student_t_df = max(float(student_t_df), 1.0)
        self.reset()

    def reset(self) -> None:
        self.W = 0.0
        self.W2 = 0.0
        self.M = 0.0
        self.mean = np.zeros(self.d, dtype=np.float64)
        self.S = np.zeros((self.d, self.d), dtype=np.float64)
        self.has_updated = False
        self.warmup_steps_done = 0
        self.m_score = self.ref.m0.copy()
        self.L_score = self.ref.L_edge.copy()
        self.n_eff = float(self.ref.n_fit)
        self.lam = 0.0
        self.trace_over_d = self.ref.trace_edge_over_d
        self.source_prior_r = 0.0
        self.source_prior_W = 0.0
        self.source_prior_W2 = 0.0
        self.last_w_sum = 0.0

    def clone(self) -> "GenericF3EstimatorV51":
        c = GenericF3EstimatorV51(
            self.mode, self.ref, eig_floor_override=self.eig_floor, lam_min=self.lam_min,
            w0_mode=self.w0_mode, w0_temp_t0=self.w0_temp_t0, w0_warmup_windows=self.w0_warmup_windows,
            forgetting_gamma=self.forgetting_gamma, inlier_kernel=self.inlier_kernel, student_t_df=self.student_t_df,
        )
        sc, arr = self.export_state("c")
        c.restore_state(sc, arr, "c")
        return c

    def is_in_warmup(self) -> bool:
        return self.w0_mode == "delayed_commit" and (self.warmup_steps_done < self.w0_warmup_windows)

    def score_only_with_residual(self, x_w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(x_w, dtype=np.float64)
        res, d_sq = standardized_residual_and_maha(arr, self.m_score, self.L_score)
        pred = (d_sq > self.ref.tau_0).astype(np.uint8)
        return pred, d_sq, res

    def score_only(self, x_w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pred, d_sq, _ = self.score_only_with_residual(x_w)
        return pred, d_sq

    def f3_inlier_prob(self, d_sq: np.ndarray) -> np.ndarray:
        ds = np.maximum(0.0, np.asarray(d_sq, dtype=np.float64))
        if (not self.has_updated) or (self.M <= 1e-12):
            logits = 0.5 * (float(self.d) * self.ref.log_k_orig - ds * self.ref.one_minus_inv_k_orig)
            return scipy.special.expit(logits)
        _, log_k_t = contraction_log_k(self.M, self.ref.log_k_orig, self.ref.log_k_cal)
        if self.inlier_kernel == "student_t":
            return student_t_inlier_prob(ds, self.d, log_k_t, self.student_t_df)
        logits = 0.5 * (float(self.d) * log_k_t - ds * (1.0 - math.exp(-log_k_t)))
        return scipy.special.expit(logits)

    def _merge_window_stats(self, w_sum: float, w2_sum: float, mu_w: np.ndarray, S_w: np.ndarray) -> None:
        if w_sum <= W_SUM_MIN_GUARD or w2_sum <= W2_SUM_MIN_GUARD:
            return
        if self.W == 0.0:
            self.W = w_sum
            self.W2 = w2_sum
            self.mean = mu_w.copy()
            self.S = 0.5 * (S_w + S_w.T)
        else:
            if self.forgetting_gamma < 1.0:
                g_eff = self.forgetting_gamma ** min(float(w_sum), 1.0)
                self.W *= g_eff
                self.W2 *= (g_eff * g_eff)
                self.S = self.S * g_eff
            if self.W <= W_SUM_MIN_GUARD or self.W2 <= W2_SUM_MIN_GUARD:
                self.W = w_sum
                self.W2 = w2_sum
                self.mean = mu_w.copy()
                self.S = 0.5 * (S_w + S_w.T)
            else:
                W_new = self.W + w_sum
                delta = mu_w - self.mean
                ratio = w_sum / W_new
                self.mean = self.mean + ratio * delta
                self.S = self.S + S_w + (self.W * ratio) * np.outer(delta, delta)
                self.S = 0.5 * (self.S + self.S.T)
                self.W = W_new
                self.W2 = self.W2 + w2_sum
        self.M = self.M + w_sum
        cov_reg, n_eff, lam, tr_d = regularize_covariance(
            self.S, self.W, self.W2, self.d, RIDGE, eig_floor=self.eig_floor, lam_min=self.lam_min
        )
        self.L_score = scipy.linalg.cholesky(cov_reg, lower=True, check_finite=True)
        self.m_score = self.mean.copy()
        self.n_eff = n_eff
        self.lam = lam
        self.trace_over_d = tr_d

    def update_after_score(
        self,
        x_w: np.ndarray,
        d_sq: np.ndarray,
        pred: np.ndarray,
        external_gate: Optional[np.ndarray] = None,
    ) -> Tuple[dict, Optional[np.ndarray]]:
        arr = np.asarray(x_w, dtype=np.float64)
        n_w = int(arr.shape[0])
        d_med, d_p90 = np.quantile(d_sq, (0.50, 0.90))
        pred_rate = float(np.mean(pred))
        mean_l2_drift_before = float(np.linalg.norm(self.m_score - self.ref.m0))
        W_before = self.W
        M_before = self.M
        trace_over_d_before = self.trace_over_d

        w_sum = 0.0
        u_used = 0.0
        log_k_used = self.ref.log_k_orig
        p_vals: Optional[np.ndarray] = None
        w_out: Optional[np.ndarray] = None

        if self.mode != "B1":
            in_first_or_warmup = (not self.has_updated) or self.is_in_warmup()
            if not self.has_updated:
                p_edge = self.f3_inlier_prob(d_sq)
                p_vals = p_edge
                if self.w0_mode == "uniform":
                    w = np.full(n_w, 1.0 / float(n_w), dtype=np.float64)
                    r = float(np.mean(p_edge))
                    self.source_prior_r = r
                    if r > 0.0:
                        W_p = r * (self.ref.n_fit / float(n_w))
                        W2_p = (W_p * W_p) / self.ref.n_fit
                        self.source_prior_W = W_p
                        self.source_prior_W2 = W2_p
                        self.W = W_p
                        self.W2 = W2_p
                        self.mean = self.ref.m0.copy()
                        self.S = W_p * self.ref.cov_sym
                    self.has_updated = True
                    self.warmup_steps_done += 1
                elif self.w0_mode == "edge_gated":
                    w = p_edge / float(n_w)
                    w_try = float(np.sum(w))
                    if w_try > W_SUM_MIN_GUARD:
                        r = float(np.mean(p_edge))
                        self.source_prior_r = r
                        if r > 0.0:
                            W_p = r * (self.ref.n_fit / float(n_w))
                            W2_p = (W_p * W_p) / self.ref.n_fit
                            self.source_prior_W = W_p
                            self.source_prior_W2 = W2_p
                            self.W = W_p
                            self.W2 = W2_p
                            self.mean = self.ref.m0.copy()
                            self.S = W_p * self.ref.cov_sym
                        self.has_updated = True
                        self.warmup_steps_done += 1
                else:
                    # robust_self_norm or delayed_commit first window
                    w = compute_robust_self_norm_weights(arr, d_sq, self.d, self.w0_temp_t0)
                    r = float(np.dot(w, p_edge))
                    self.source_prior_r = r
                    if r > 0.0:
                        W_p = r * (self.ref.n_fit / float(n_w))
                        W2_p = (W_p * W_p) / self.ref.n_fit
                        self.source_prior_W = W_p
                        self.source_prior_W2 = W2_p
                        self.W = W_p
                        self.W2 = W2_p
                        self.mean = self.ref.m0.copy()
                        self.S = W_p * self.ref.cov_sym
                    self.has_updated = True
                    self.warmup_steps_done += 1
            elif in_first_or_warmup:
                # delayed_commit subsequent warm-up windows: stay robust without external lock-out
                p_vals = self.f3_inlier_prob(d_sq)
                w = compute_robust_self_norm_weights(arr, d_sq, self.d, self.w0_temp_t0)
                self.warmup_steps_done += 1
            else:
                if self.M > 1e-12:
                    u_used, log_k_used = contraction_log_k(self.M, self.ref.log_k_orig, self.ref.log_k_cal)
                p_vals = self.f3_inlier_prob(d_sq)
                if external_gate is not None:
                    g = np.clip(np.asarray(external_gate, dtype=np.float64).reshape(-1), 0.0, 1.0)
                    if g.shape != (n_w,) or not np.isfinite(g).all():
                        raise ValueError("Invalid external_gate passed to GenericF3EstimatorV51.update_after_score")
                    p_eff = p_vals * g
                else:
                    p_eff = p_vals
                w = p_eff / float(n_w)

            w_out = w.copy()
            w_sum = float(np.sum(w))
            w2_sum = float(np.sum(w * w))
            self.last_w_sum = w_sum
            if w_sum > W_SUM_MIN_GUARD and w2_sum > W2_SUM_MIN_GUARD:
                alpha = w / w_sum
                mu_w = alpha @ arr
                C_w = arr - mu_w
                S_w = 0.5 * (((C_w * w[:, None]).T @ C_w) + ((C_w * w[:, None]).T @ C_w).T)
                self._merge_window_stats(w_sum, w2_sum, mu_w, S_w)

        if p_vals is None:
            p_mean = p_p10 = p_p50 = p_p90 = 1.0
        else:
            p_mean = float(np.mean(p_vals))
            p_p10, p_p50, p_p90 = [float(v) for v in np.quantile(p_vals, (0.10, 0.50, 0.90))]

        trace = {
            "pred_rate": pred_rate, "d_med": float(d_med), "d_p90": float(d_p90),
            "w_win": w_sum, "W_before": W_before, "W_after": self.W,
            "M_before": M_before, "M_after": self.M, "u_used": u_used, "log_k_used": log_k_used,
            "n_eff": self.n_eff, "lam": self.lam, "mean_l2_drift": mean_l2_drift_before,
            "trace_over_d_before": trace_over_d_before, "trace_over_d": self.trace_over_d,
            "p_inlier_mean": p_mean, "p_inlier_p10": p_p10, "p_inlier_p50": p_p50, "p_inlier_p90": p_p90,
        }
        return trace, w_out

    def export_state(self, prefix: str) -> Tuple[dict, Dict[str, np.ndarray]]:
        scalars = {
            "d": int(self.d), "mode": str(self.mode),
            "eig_floor": float(self.eig_floor), "lam_min": float(self.lam_min),
            "w0_mode": str(self.w0_mode), "w0_temp_t0": float(self.w0_temp_t0),
            "w0_warmup_windows": int(self.w0_warmup_windows),
            "forgetting_gamma": float(self.forgetting_gamma),
            "inlier_kernel": str(self.inlier_kernel), "student_t_df": float(self.student_t_df),
            "has_updated": bool(self.has_updated), "warmup_steps_done": int(self.warmup_steps_done),
            "W": float(self.W), "W2": float(self.W2), "M": float(self.M),
            "n_eff": float(self.n_eff), "lam": float(self.lam), "trace_over_d": float(self.trace_over_d),
            "source_prior_r": float(self.source_prior_r), "source_prior_W": float(self.source_prior_W),
            "source_prior_W2": float(self.source_prior_W2), "last_w_sum": float(self.last_w_sum),
        }
        arrays = {
            f"{prefix}_mean": np.ascontiguousarray(self.mean, dtype=np.float64),
            f"{prefix}_S": np.ascontiguousarray(self.S, dtype=np.float64),
            f"{prefix}_m_score": np.ascontiguousarray(self.m_score, dtype=np.float64),
            f"{prefix}_L_score": np.ascontiguousarray(self.L_score, dtype=np.float64),
        }
        return scalars, arrays

    def restore_state(self, scalars: dict, arrays: Dict[str, np.ndarray], prefix: str) -> None:
        if int(scalars["d"]) != self.d or str(scalars["mode"]) != self.mode:
            raise ValueError(f"Estimator state mismatch on {prefix}")
        self.eig_floor = float(scalars.get("eig_floor", self.eig_floor))
        self.lam_min = float(scalars.get("lam_min", self.lam_min))
        self.w0_mode = str(scalars.get("w0_mode", self.w0_mode))
        self.w0_temp_t0 = float(scalars.get("w0_temp_t0", self.w0_temp_t0))
        self.w0_warmup_windows = int(scalars.get("w0_warmup_windows", self.w0_warmup_windows))
        self.forgetting_gamma = float(scalars.get("forgetting_gamma", self.forgetting_gamma))
        self.inlier_kernel = str(scalars.get("inlier_kernel", self.inlier_kernel))
        self.student_t_df = float(scalars.get("student_t_df", self.student_t_df))
        self.has_updated = bool(scalars["has_updated"])
        self.warmup_steps_done = int(scalars.get("warmup_steps_done", 0))
        self.W = float(scalars["W"]); self.W2 = float(scalars["W2"]); self.M = float(scalars["M"])
        self.n_eff = float(scalars["n_eff"]); self.lam = float(scalars["lam"])
        self.trace_over_d = float(scalars["trace_over_d"]); self.source_prior_r = float(scalars["source_prior_r"])
        self.source_prior_W = float(scalars["source_prior_W"]); self.source_prior_W2 = float(scalars["source_prior_W2"])
        self.last_w_sum = float(scalars.get("last_w_sum", 0.0))
        self.mean = np.ascontiguousarray(arrays[f"{prefix}_mean"], dtype=np.float64).copy()
        self.S = np.ascontiguousarray(arrays[f"{prefix}_S"], dtype=np.float64).copy()
        self.m_score = np.ascontiguousarray(arrays[f"{prefix}_m_score"], dtype=np.float64).copy()
        self.L_score = np.ascontiguousarray(arrays[f"{prefix}_L_score"], dtype=np.float64).copy()


class ShortTermTrackerV51:
    """Fast-EWMA short-term Gaussian tracker run alongside long-term F3 to measure drift divergence."""

    def __init__(self, ref: GenericEdgeReference, gamma_short: float = 0.85) -> None:
        self.ref = ref
        self.d = ref.d
        self.gamma_short = float(gamma_short)
        self.reset()

    def reset(self) -> None:
        self.mean = self.ref.m0.copy()
        self.cov = self.ref.cov_sym.copy()
        self.initialized = False
        self.last_sym_kl = 0.0

    def update(self, z_f: np.ndarray, long_mean: np.ndarray, long_L: np.ndarray) -> float:
        arr = np.asarray(z_f, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0:
            mu_w = np.mean(arr, axis=0)
            if arr.shape[0] > 1:
                c = arr - mu_w
                cov_w = 0.5 * ((c.T @ c) + (c.T @ c).T) / float(arr.shape[0])
            else:
                cov_w = self.ref.cov_sym * 0.5
            if not self.initialized:
                self.mean = mu_w.copy()
                self.cov = 0.5 * (cov_w + self.ref.cov_sym)
                self.initialized = True
            else:
                a = 1.0 - self.gamma_short
                self.mean = self.gamma_short * self.mean + a * mu_w
                self.cov = self.gamma_short * self.cov + a * cov_w
            self.cov = 0.5 * (self.cov + self.cov.T) + max(self.ref.eig_floor, 0.05) * np.eye(self.d) * 0.05
        # Fast symmetric diagonalized KL surrogate using long_L whitening
        diff = scipy.linalg.solve_triangular(long_L, self.mean - long_mean, lower=True)
        mah_m = float(np.dot(diff, diff))
        inv_l_c = scipy.linalg.solve_triangular(long_L, self.cov, lower=True)
        tr_term = float(np.trace(scipy.linalg.solve_triangular(long_L, inv_l_c.T, lower=True)))
        self.last_sym_kl = max(0.0, 0.5 * (mah_m + max(0.0, tr_term - float(self.d)))) / float(self.d)
        return self.last_sym_kl

    def export_state(self, prefix: str) -> Tuple[dict, Dict[str, np.ndarray]]:
        return (
            {"gamma_short": float(self.gamma_short), "initialized": bool(self.initialized), "last_sym_kl": float(self.last_sym_kl)},
            {f"{prefix}_mean": self.mean.copy(), f"{prefix}_cov": self.cov.copy()},
        )

    def restore_state(self, scalars: dict, arrays: Dict[str, np.ndarray], prefix: str) -> None:
        self.gamma_short = float(scalars["gamma_short"])
        self.initialized = bool(scalars["initialized"])
        self.last_sym_kl = float(scalars["last_sym_kl"])
        self.mean = arrays[f"{prefix}_mean"].astype(np.float64).copy()
        self.cov = arrays[f"{prefix}_cov"].astype(np.float64).copy()


class EmpiricalBayesTrustV51:
    """Priority 4: Causal log-Bayes-factor trust mixing between frozen Edge reference and active Target reference."""

    def __init__(self, tau_b: float = 15.0, ewma_alpha: float = 0.20, kappa: float = 2.0, pi_min: float = 0.05) -> None:
        self.tau_b = max(float(tau_b), 0.5)
        self.ewma_alpha = max(0.01, min(1.0, float(ewma_alpha)))
        self.kappa = max(float(kappa), 0.25)
        self.pi_min = max(0.0, min(0.45, float(pi_min)))
        self.reset()

    def reset(self) -> None:
        self.log_bf_ewma = 0.0
        self.last_pi_target = 0.5

    def current_pi_target(self) -> float:
        p = float(scipy.special.expit(self.log_bf_ewma / self.tau_b))
        return float(np.clip(p, self.pi_min, 1.0 - self.pi_min))

    def mix_scores(self, s_tgt: np.ndarray, s_edge: np.ndarray) -> Tuple[np.ndarray, float]:
        pi_t = self.current_pi_target()
        self.last_pi_target = pi_t
        st = np.asarray(s_tgt, dtype=np.float64)
        se = np.asarray(s_edge, dtype=np.float64)
        a = math.log(max(pi_t, 1e-12)) - self.kappa * st
        b = math.log(max(1.0 - pi_t, 1e-12)) - self.kappa * se
        lse = np.logaddexp(a, b)
        return (-lse / self.kappa), pi_t

    def update_after_score(self, z_f: np.ndarray, ref_edge: GenericEdgeReference, est_tgt: GenericF3EstimatorV51) -> float:
        ll_edge = gaussian_log_density_unnorm(z_f, ref_edge.m0, ref_edge.L_edge)
        ll_tgt = gaussian_log_density_unnorm(z_f, est_tgt.m_score, est_tgt.L_score)
        diff = float(np.clip(np.mean(ll_tgt - ll_edge), -50.0, 50.0))
        self.log_bf_ewma = (1.0 - self.ewma_alpha) * self.log_bf_ewma + self.ewma_alpha * diff
        return self.current_pi_target()

    def export_state(self) -> dict:
        return {
            "tau_b": float(self.tau_b), "ewma_alpha": float(self.ewma_alpha),
            "kappa": float(self.kappa), "pi_min": float(self.pi_min),
            "log_bf_ewma": float(self.log_bf_ewma), "last_pi_target": float(self.last_pi_target),
        }

    def restore_state(self, st: dict) -> None:
        self.tau_b = float(st["tau_b"])
        self.ewma_alpha = float(st["ewma_alpha"])
        self.kappa = float(st["kappa"])
        self.pi_min = float(st["pi_min"])
        self.log_bf_ewma = float(st["log_bf_ewma"])
        self.last_pi_target = float(st["last_pi_target"])


def hash_f3_state(est: GenericF3EstimatorV51) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<i?i", int(est.d), bool(est.has_updated), int(est.warmup_steps_done)))
    for scalar in (
        float(est.W), float(est.W2), float(est.M), float(est.n_eff), float(est.lam),
        float(est.trace_over_d), float(est.source_prior_r), float(est.source_prior_W), float(est.source_prior_W2),
        float(est.eig_floor), float(est.lam_min), float(est.forgetting_gamma),
    ):
        h.update(struct.pack("<d", scalar))
    for arr in (est.mean, est.S, est.m_score, est.L_score):
        a = np.ascontiguousarray(arr, dtype=np.float64)
        h.update(struct.pack("<II", a.ndim, a.size))
        h.update(a.tobytes())
    return h.hexdigest()
