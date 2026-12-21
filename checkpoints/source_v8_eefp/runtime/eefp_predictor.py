"""V8 Early-Exit Failure Prediction (EEFP) Meta-Predictor for GAN-VAE IDS.

Adapted from:
  Kubaty, P., Szatkowski, F., Choczynski, G., Nalisnick, E., & Wojcik, B. (2026).
  "Rethinking Calibration for Early-Exit Neural Networks", ICML 2026 (PMLR v306).
  https://github.com/gmum/rethinking-calibration-for-eenns

Implements:
  - EEFlattenMLP: lightweight 2-layer MLP predicting optimal stopping probability
    p(otimes_1 = 1 | x), where otimes_1 = 1 iff (y1 == y) or (y2 != y and y3 != y).
  - Encoder-only Exit 1 feature extraction (ZERO decoder forward calls).
  - Dual-direction Exit 1 gating: exits early on confident Normal AND confident
    Attack / futile samples where Exit 2 (Decoder) and Exit 3 (Midstream AT +
    Session Behavior) would not improve the decision.
"""
from pathlib import Path
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score


FEATURE_NAMES = [
    'y1_hat',
    'score_1_log',
    'margin_1_signed_log',
    'latent_maha_log',
    'est_recon_log',
    'latent_l2',
    'latent_max',
    'mu_mean',
    'mu_std',
    'mu_min',
    'mu_max',
    'x_energy_mean',
    'x_energy_max',
    'pkt_len_log',
    'payload_len_log',
    'is_tcp',
    'is_udp',
    'is_mqtt',
    'has_payload',
    'flag_fin',
    'flag_syn',
    'flag_rst',
    'flag_psh',
    'flag_ack',
    'flag_urg',
    'unsupported',
    'pre_mask',
    'pre_score_clipped',
    'permit',
    'div_support_log',
    'div_upper_ratio_log',
    'div_enc_normal',
    'core_allowed',
    'behavior_bad',
    'protocol_error',
    'online_ref_active',
    'online_ref_normal',
    'online_ref_score_log',
]

EXIT2_FEATURE_NAMES = [
    'y2_hat',
    'score_2_log',
    'margin_2_signed_log',
    'rec_real_norm_log',
    'maha_real_norm_log',
    'nearest_real_norm_log',
    'rec_est_gap_signed_log',
    'score_shift_12_signed_log',
    'agree_12',
    'div_accepted_2',
    'div_score_2_log',
    'dominant_channel_2',
]


def _signed_log1p(v):
    v = np.asarray(v, dtype=np.float64)
    return np.sign(v) * np.log1p(np.abs(v))


class EEFlattenMLP(nn.Module):
    """Lightweight 2-layer MLP meta-classifier (Kubaty et al., ICML 2026)."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, depth: int = 2, dropout: float = 0.0):
        super().__init__()
        if depth < 2:
            raise ValueError('depth must be >= 2')
        layers = []
        for i in range(depth):
            in_f = in_dim if i == 0 else hidden_dim
            out_f = 1 if i == depth - 1 else hidden_dim
            layers.append(nn.Linear(in_f, out_f))
            if i < depth - 1:
                layers.append(nn.ReLU())
                if dropout and dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(-1)


def compute_eefp_targets(y1, y2, y3, y_true):
    """Equation (2) of Kubaty et al. (ICML 2026), matching eval.py:compute_meta_losses.

    otimes_1 = 1 iff (y1 == y_true) OR (y2 != y_true AND y3 != y_true).
    """
    y1 = np.asarray(y1, dtype=bool)
    y2 = np.asarray(y2, dtype=bool)
    y3 = np.asarray(y3, dtype=bool)
    yt = np.asarray(y_true, dtype=bool)
    c1 = (y1 == yt)
    c2 = (y2 == yt)
    c3 = (y3 == yt)
    all_later_wrong = (~c2) & (~c3)
    return (c1 | all_later_wrong).astype(np.float32)


def compute_eefp_targets_exit2(y2, y3, y_true):
    """Equation (2) of Kubaty et al. (ICML 2026) for Exit m=2 with E=3.

    otimes_2 = 1 iff (y2 == y_true) OR (y3 != y_true).
    """
    y2 = np.asarray(y2, dtype=bool)
    y3 = np.asarray(y3, dtype=bool)
    yt = np.asarray(y_true, dtype=bool)
    c2 = (y2 == yt)
    c3 = (y3 == yt)
    return (c2 | (~c3)).astype(np.float32)


def compute_ccct_targets(y1, y_true):
    """Appendix E of Kubaty et al. (ICML 2026): Confidence Corrector with Confidence Target.

    otimes'_1 = 1 iff (y1 == y_true).
    """
    return (np.asarray(y1, dtype=bool) == np.asarray(y_true, dtype=bool)).astype(np.float32)


def compute_eefp_auroc(confidence_scores, targets):
    """Equation (5) of Kubaty et al. (ICML 2026): EEFP Score = AUROC(c_n,1, otimes_n,1)."""
    t = np.asarray(targets, dtype=int)
    if len(np.unique(t)) < 2:
        return None
    return float(roc_auc_score(t, np.asarray(confidence_scores, dtype=np.float64)))


def extract_exit1_signals(
    source,
    diversity,
    raw,
    physical,
    pre_mask,
    pre_score,
    permit,
    core_allowed,
    behavior_bad,
    protocol_error,
    media_eligible=None,
    online_refs=None,
):
    """Compute Exit 1 encoder-only prediction and feature matrix (ZERO decoder calls)."""
    raw = np.asarray(raw, dtype=np.float32)
    physical = np.asarray(physical, dtype=np.float32)
    n = len(raw)
    b = source.bundle
    tau = float(b['threshold'])

    # Single batched encoder pass (reconstruct=False => 0 decoder rows!)
    view = raw.copy()
    view[:, 56:] = 0.0
    x, mu, _ = source.embedding(view, reconstruct=False)

    # Latent Mahalanobis distance normalized by source divisor
    d = mu - b['latent_center']
    maha_raw = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', d, b['latent_precision'], d), 0.0))
    maha_norm = maha_raw / float(b['divisors'][1])

    # Estimated reconstruction error via frozen encoder-only MLP head (no decoder!)
    x_e_mean = np.log1p((x * x).mean(1)).astype(np.float32)
    x_e_max = np.log1p(np.abs(x).max(1)).astype(np.float32)
    h = np.c_[mu, x_e_mean, x_e_max].astype(np.float32)
    h_scaled = ((h - diversity.a['head_center']) / diversity.a['head_scale']).astype(np.float32)
    with torch.inference_mode():
        est = diversity.head(torch.from_numpy(h_scaled)).numpy().ravel()
    if diversity.a.get('log_reconstruction_target'):
        est_rec = np.exp(np.clip(est, -30.0, 20.0))
    else:
        est_rec = np.maximum(est, 0.0)
    est_rec_norm = est_rec / float(b['divisors'][0])

    # Support & protocol violation flags
    unsupported = (np.abs(raw[:, b['constant_indices']] - b['constant_values']) > 1e-6).any(1)
    pre_m = np.asarray(pre_mask, dtype=bool)
    pre_s = np.asarray(pre_score, dtype=np.float64)
    perm = np.asarray(permit, dtype=bool)
    core_ok = np.ones(n, dtype=bool) if core_allowed is None else np.asarray(core_allowed, dtype=bool)
    beh_bad = np.zeros(n, dtype=bool) if behavior_bad is None else np.asarray(behavior_bad, dtype=bool)
    proto_err = np.zeros(n, dtype=bool) if protocol_error is None else np.asarray(protocol_error, dtype=bool)

    # Encoder-only DiversityExit check (ZERO decoder calls!)
    from diversity import categories as div_categories
    cat = div_categories(raw)
    div_support = np.full(n, 10.0, dtype=np.float64)
    div_upper_ratio = np.full(n, 10.0, dtype=np.float64)
    div_enc_normal = np.zeros(n, dtype=bool)
    for k, state in diversity.a['groups'].items():
        take = np.flatnonzero(perm & (cat == k))
        if not len(take):
            continue
        q = (np.log1p(raw[take][:, state['cols']]) - state['center']) / state['scale']
        near = state['knn'].query(q, k=1, workers=1)[0] / state['near_cut']
        dd = mu[take] - state['mu_center']
        maha_g = np.maximum(np.einsum('ij,jk,ik->i', dd, state['precision'], dd), 0.0) / state['maha_cut']
        sup = np.maximum(near, maha_g)
        bad_const = (np.abs(raw[take][:, state['constant_cols']] - state['constant_values']) > 1e-6).any(1)
        err_b = state.get('error_bound', diversity.a['error_bound'])
        up = np.exp(np.clip(est[take] + err_b, -30.0, 20.0)) if diversity.a.get('log_reconstruction_target') else np.maximum(est[take] + err_b, 0.0)
        ratio = up / float(state['rec_cut'])
        div_support[take] = np.clip(sup, 0.0, 100.0)
        div_upper_ratio[take] = np.clip(ratio, 0.0, 100.0)
        div_enc_normal[take] = (sup <= 1.0) & (~bad_const) & (ratio < 1.0)

    # Causal online latent/kNN reference sync from prior-deployed TargetReference / MediaTarget (0 Decoder calls!)
    online_ref_active = np.zeros(n, dtype=bool)
    online_ref_normal = np.zeros(n, dtype=bool)
    online_ref_score = np.full(n, 10.0, dtype=np.float64)
    already_norm = pre_m | div_enc_normal
    filtered_refs = []
    if online_refs:
        for state, ix in online_refs:
            ix_a = np.asarray(ix, dtype=int)
            ix_a = ix_a[~already_norm[ix_a]]
            if len(ix_a):
                filtered_refs.append((state, ix_a))
    if filtered_refs:
        need = np.unique(np.concatenate([ix_a for _, ix_a in filtered_refs]))
        x_raw, mu_raw, _ = source.embedding(raw[need], reconstruct=False)
        pos = {int(g): i for i, g in enumerate(need)}
        for state, idx_a in filtered_refs:
            loc = np.asarray([pos[int(j)] for j in idx_a], dtype=int)
            dd = mu_raw[loc] - state['center']
            maha_r = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', dd, state['precision'], dd), 0.0)) / float(state['cuts'][1])
            knn_r = np.log1p(state['knn'].kneighbors(x_raw[loc, :56], return_distance=True)[0][:, 0]) / float(state['cuts'][2])
            r_score = np.maximum(maha_r, knn_r)
            online_ref_active[idx_a] = True
            online_ref_score[idx_a] = np.minimum(online_ref_score[idx_a], np.clip(r_score, 0.0, 100.0))
            online_ref_normal[idx_a] |= (r_score <= 0.90)

    # Exit 1 anomaly score and binary decision y1_hat (Encoder-only, 0 Decoder calls)
    score_1 = np.maximum(maha_norm, est_rec_norm).astype(np.float64)
    definite_attack = unsupported | beh_bad | proto_err
    score_1[definite_attack] = np.maximum(score_1[definite_attack], tau + 1.0)
    definite_normal = (pre_m | div_enc_normal | online_ref_normal) & (~definite_attack)
    div_proxy = np.clip(np.maximum(div_support, div_upper_ratio), 0.0, 1.0)
    online_proxy = np.clip(online_ref_score, 0.0, 1.0)
    normal_proxy = np.where(pre_m, np.clip(pre_s, 0.0, 1.0), np.where(div_enc_normal, div_proxy, online_proxy))
    score_1[definite_normal] = np.minimum(score_1[definite_normal], normal_proxy[definite_normal] * tau)
    y1_hat = ((score_1 > tau) | definite_attack) & (~definite_normal)
    margin_1 = score_1 - tau

    # Clean, bounded float32 meta-feature vector (38 features, zero network identity)
    pre_s_clip = np.where(np.isfinite(pre_s), np.clip(pre_s, 0.0, 10.0), 10.0)
    feats = np.column_stack([
        y1_hat.astype(np.float32),
        np.log1p(np.maximum(score_1, 0.0)),
        _signed_log1p(margin_1),
        np.log1p(np.maximum(maha_norm, 0.0)),
        np.log1p(np.maximum(est_rec_norm, 0.0)),
        np.log1p((mu * mu).mean(1)),
        np.log1p(np.abs(mu).max(1)),
        mu.mean(1),
        mu.std(1),
        mu.min(1),
        mu.max(1),
        x_e_mean,
        x_e_max,
        np.log1p(np.maximum(physical[:, 0], 0.0)),
        np.log1p(np.maximum(physical[:, 12], 0.0)),
        (physical[:, 6] > 0).astype(np.float32),
        (physical[:, 7] > 0).astype(np.float32),
        (physical[:, 26] > 0).astype(np.float32),
        (physical[:, 12] > 0).astype(np.float32),
        (physical[:, 14] > 0).astype(np.float32),
        (physical[:, 15] > 0).astype(np.float32),
        (physical[:, 16] > 0).astype(np.float32),
        (physical[:, 17] > 0).astype(np.float32),
        (physical[:, 18] > 0).astype(np.float32),
        (physical[:, 19] > 0).astype(np.float32),
        unsupported.astype(np.float32),
        pre_m.astype(np.float32),
        pre_s_clip.astype(np.float32),
        perm.astype(np.float32),
        np.log1p(np.maximum(div_support, 0.0)),
        np.log1p(np.maximum(div_upper_ratio, 0.0)),
        div_enc_normal.astype(np.float32),
        core_ok.astype(np.float32),
        beh_bad.astype(np.float32),
        proto_err.astype(np.float32),
        online_ref_active.astype(np.float32),
        online_ref_normal.astype(np.float32),
        np.log1p(np.maximum(online_ref_score, 0.0)),
    ]).astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0, posinf=20.0, neginf=-20.0)

    return dict(
        features=feats,
        y1_hat=y1_hat,
        score_1=score_1,
        margin_1=margin_1,
        tau=tau,
        definite_attack=definite_attack,
        definite_normal=definite_normal,
        core_allowed=core_ok,
        media_eligible=np.zeros(n, dtype=bool) if media_eligible is None else np.asarray(media_eligible, dtype=bool),
        est_rec_norm=est_rec_norm,
        unsupported=unsupported,
        online_ref_normal=online_ref_normal,
    )


def extract_exit2_signals(exit1_signals, src_channels, source, div_accepted, div_score, idx=None):
    """Compute Exit 2 prediction and history-augmented meta-features (rec, maha, nearest)."""
    sl = slice(None) if idx is None else np.asarray(idx, dtype=int)
    f1 = exit1_signals['features'][sl]
    y1 = exit1_signals['y1_hat'][sl]
    s1 = exit1_signals['score_1'][sl]
    est_rec_norm = exit1_signals['est_rec_norm'][sl]
    unsup = exit1_signals['unsupported'][sl]
    def_atk = exit1_signals['definite_attack'][sl]

    divisors = np.asarray(source.bundle['divisors'], dtype=np.float64)
    tau = float(source.bundle['threshold'])
    ch_norm = np.asarray(src_channels, dtype=np.float64) / divisors
    rec_norm = ch_norm[:, 0]
    maha_norm = ch_norm[:, 1]
    near_norm = ch_norm[:, 2]

    score_src = ch_norm.max(axis=1)
    score_src[unsup] = np.maximum(score_src[unsup], tau + 1.0)
    src_attack = score_src > tau

    div_ok = np.asarray(div_accepted, dtype=bool) & (~def_atk)
    div_sc = np.asarray(div_score, dtype=np.float64)
    score_2 = score_src.copy()
    score_2[div_ok] = np.minimum(score_2[div_ok], div_sc[div_ok] * tau)
    score_2[def_atk] = np.maximum(score_2[def_atk], tau + 1.0)
    y2_hat = (src_attack | def_atk) & (~div_ok)
    margin_2 = score_2 - tau

    div_s_clip = np.where(np.isfinite(div_sc), np.clip(div_sc, 0.0, 10.0), 10.0)
    dom_ch = np.argmax(ch_norm, axis=1).astype(np.float32) / 2.0
    features_local = np.column_stack([
        y2_hat.astype(np.float32),
        np.log1p(np.maximum(score_2, 0.0)),
        _signed_log1p(margin_2),
        np.log1p(np.maximum(rec_norm, 0.0)),
        np.log1p(np.maximum(maha_norm, 0.0)),
        np.log1p(np.maximum(near_norm, 0.0)),
        _signed_log1p(rec_norm - est_rec_norm),
        _signed_log1p(score_2 - s1),
        (y1 == y2_hat).astype(np.float32),
        div_ok.astype(np.float32),
        np.log1p(np.maximum(div_s_clip, 0.0)),
        dom_ch,
    ]).astype(np.float32)
    features_local = np.nan_to_num(features_local, nan=0.0, posinf=20.0, neginf=-20.0)
    features_hist = np.concatenate([f1, features_local], axis=1).astype(np.float32)

    return dict(
        features_local=features_local,
        features_hist=features_hist,
        y2_hat=y2_hat,
        src_attack=src_attack,
        score_2=score_2,
        margin_2=margin_2,
    )


class EEFPPredictor:
    """Loaded V8/V8.1 EEFP Meta-Classifiers for Exit 1 and Exit 2 (With History) gating."""

    def __init__(self, artifact_path=None):
        path = Path(artifact_path) if artifact_path else (Path(__file__).resolve().parent / 'eefp_model.joblib')
        self.path = path
        self.artifact = joblib.load(path)
        self.center = np.asarray(self.artifact['feature_center'], dtype=np.float32)
        self.scale = np.asarray(self.artifact['feature_scale'], dtype=np.float32)
        self.tau_normal = float(self.artifact['tau_normal'])
        self.tau_attack = float(self.artifact['tau_attack'])
        self.model = EEFlattenMLP(
            in_dim=int(self.artifact['in_dim']),
            hidden_dim=int(self.artifact['hidden_dim']),
            depth=int(self.artifact.get('depth', 2)),
            dropout=float(self.artifact.get('dropout', 0.0)),
        )
        self.model.load_state_dict(self.artifact['state_dict'])
        self.model.eval()

        exit2_cfg = self.artifact.get('exit2')
        self.has_exit2 = exit2_cfg is not None
        if self.has_exit2:
            self.center_2 = np.asarray(exit2_cfg['feature_center'], dtype=np.float32)
            self.scale_2 = np.asarray(exit2_cfg['feature_scale'], dtype=np.float32)
            self.tau_normal_2 = float(exit2_cfg['tau_normal'])
            self.tau_attack_2 = float(exit2_cfg['tau_attack'])
            self.use_history_2 = bool(exit2_cfg.get('use_history', True))
            self.model_2 = EEFlattenMLP(
                in_dim=int(exit2_cfg['in_dim']),
                hidden_dim=int(exit2_cfg['hidden_dim']),
                depth=int(exit2_cfg.get('depth', 2)),
                dropout=float(exit2_cfg.get('dropout', 0.0)),
            )
            self.model_2.load_state_dict(exit2_cfg['state_dict'])
            self.model_2.eval()

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = (np.asarray(features, dtype=np.float32) - self.center) / self.scale
        x = np.clip(x, -20.0, 20.0)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(x))
            probs = torch.sigmoid(logits).numpy()
        return probs.astype(np.float64)

    def predict_proba_exit2(self, features: np.ndarray) -> np.ndarray:
        if not self.has_exit2:
            raise RuntimeError('Loaded EEFP artifact does not contain Exit 2 head')
        x = (np.asarray(features, dtype=np.float32) - self.center_2) / self.scale_2
        x = np.clip(x, -20.0, 20.0)
        with torch.inference_mode():
            logits = self.model_2(torch.from_numpy(x))
            probs = torch.sigmoid(logits).numpy()
        return probs.astype(np.float64)

    def decide_exit1(self, signals: dict, tau_normal=None, tau_attack=None):
        tn = self.tau_normal if tau_normal is None else float(tau_normal)
        ta = self.tau_attack if tau_attack is None else float(tau_attack)
        p_exit = self.predict_proba(signals['features'])
        y1 = signals['y1_hat']
        exit1_normal = (~y1) & (~signals['definite_attack']) & (p_exit >= tn)
        at_rescuable = (signals['core_allowed'] | signals.get('media_eligible', False)) & (~signals['definite_attack'])
        exit1_attack = y1 & (~at_rescuable) & (p_exit >= ta)
        exit1_mask = exit1_normal | exit1_attack
        return dict(
            p_exit=p_exit,
            exit1_mask=exit1_mask,
            exit1_normal=exit1_normal,
            exit1_attack=exit1_attack,
            y1_hat=y1,
            score_1=signals['score_1'],
        )

    def decide_exit2(self, exit2_signals: dict, definite_attack, exit3_rescuable, own_risk,
                     tau_normal_2=None, tau_attack_2=None):
        tn2 = self.tau_normal_2 if tau_normal_2 is None else float(tau_normal_2)
        ta2 = self.tau_attack_2 if tau_attack_2 is None else float(tau_attack_2)
        feats = exit2_signals['features_hist'] if self.use_history_2 else exit2_signals['features_local']
        p_exit2 = self.predict_proba_exit2(feats)
        y2 = exit2_signals['y2_hat']
        def_atk = np.asarray(definite_attack, dtype=bool)
        ex3_res = np.asarray(exit3_rescuable, dtype=bool)
        own_r = np.asarray(own_risk, dtype=bool)
        exit2_normal = (~y2) & (~def_atk) & (~own_r) & (p_exit2 >= tn2)
        exit2_attack = y2 & (~ex3_res) & (p_exit2 >= ta2)
        exit2_mask = exit2_normal | exit2_attack
        return dict(
            p_exit2=p_exit2,
            exit2_mask=exit2_mask,
            exit2_normal=exit2_normal,
            exit2_attack=exit2_attack,
            y2_hat=y2,
            score_2=exit2_signals['score_2'],
        )
