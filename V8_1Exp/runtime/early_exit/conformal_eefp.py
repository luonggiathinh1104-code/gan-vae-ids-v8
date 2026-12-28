"""Label-free Split-Conformal & Learn-then-Test (LTT) Early-Exit Predictor (T3).

Zero-attack-label self-supervised consistency + nominal-benign split-conformal early-exit calibration:
  1. Target for Exit-1 & Exit-2 meta-classifiers is consistency with the full
     Exit-3 pipeline (`y1_conf == y3` and `y2_conf == y3`), using ZERO attack labels.
  2. Split-conformal p-values on held-out nominal benign calibration scores guarantee
     FPR <= alpha on exchangeable benign samples.
  3. Uncertainty-band two-threshold gating (tau_low, tau_high) is calibrated via
     Learn-then-Test (LTT) with exact finite-sample binomial bounds + Bonferroni FWER
     control so P(exit != y3) <= epsilon with probability >= 1 - delta.
  4. Window-level AT reservation count uses finite-population Serfling-Hoeffding
     sampling bounds instead of a hard-coded `128` constant.
"""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from runtime.paths import RUNTIME_DIR
from runtime.core.onnx_backend import OnnxRunner, get_precision
from runtime.io.portable_io import load_portable
from runtime.early_exit.eefp_predictor import _sigmoid


MANIFEST_SCHEMA = 'eefp_bundle_manifest_v1'
CONFORMAL_HEAD_NAMES = ('eefp_exit1_conformal.onnx', 'eefp_exit2_conformal.onnx')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def _verify_strict_manifest_before_unpickle(path: Path) -> tuple[dict, str]:
    manifest_path = path.parent / 'MANIFEST.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f'Missing required Strict Conformal EEFP MANIFEST.json next to {path} '
            f'(no silent fallback)'
        )
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest.decode('utf-8'))
    if not isinstance(manifest, dict) or manifest.get('schema') != MANIFEST_SCHEMA:
        raise ValueError(f'Invalid MANIFEST.json schema in {manifest_path}: {manifest.get("schema")!r}')
    if not manifest.get('version'):
        raise ValueError(f'MANIFEST.json missing version in {manifest_path}')
    files_map = manifest.get('files')
    if not isinstance(files_map, dict) or not files_map:
        raise ValueError(f'MANIFEST.json missing non-empty files map in {manifest_path}')
    if path.name not in files_map:
        raise ValueError(f'Artifact filename {path.name!r} is not listed in {manifest_path}')
    pkl_meta = files_map[path.name]
    exp_bytes = int(pkl_meta['bytes'])
    exp_sha = str(pkl_meta['sha256']).lower()
    act_bytes = int(path.stat().st_size)
    act_sha = _sha256_file(path).lower()
    if act_bytes != exp_bytes or act_sha != exp_sha:
        raise ValueError(
            f'Strict Conformal EEFP pkl integrity mismatch BEFORE unpickle ({path}): '
            f'bytes {act_bytes} vs {exp_bytes}, sha256 {act_sha} vs {exp_sha}'
        )
    return manifest, hashlib.sha256(raw_manifest).hexdigest()


def _verify_strict_onnx_heads(onnx_base_dir: Path, manifest: dict, active_prec: str) -> dict[str, str]:
    models_root = onnx_base_dir / 'models'
    if not models_root.is_dir():
        raise FileNotFoundError(
            f'Conformal EEFP artifact requires co-located sibling models/ directory under {onnx_base_dir} '
            f'(no silent fallback to default runtime/models/)'
        )
    files_map = manifest['files']
    certified_precs = sorted({
        k.split('/')[1]
        for k in files_map
        if k.startswith('models/') and len(k.split('/')) == 3
    })
    for hname in CONFORMAL_HEAD_NAMES:
        rel_active = f'models/{active_prec}/{hname}'
        if rel_active not in files_map:
            raise ValueError(
                f'Active precision {active_prec!r} head {rel_active!r} is not certified in MANIFEST.json'
            )

    present_precs = sorted(p.name for p in models_root.iterdir() if p.is_dir())
    precs_to_check = sorted(set(present_precs) | {active_prec})
    verified: dict[str, str] = {}
    for prec in precs_to_check:
        if prec not in certified_precs:
            raise ValueError(
                f'Uncertified precision directory models/{prec}/ present under {onnx_base_dir} '
                f'(certified={certified_precs})'
            )
        for hname in CONFORMAL_HEAD_NAMES:
            rel = f'models/{prec}/{hname}'
            if rel not in files_map:
                raise ValueError(f'Missing manifest entry for {rel}')
            meta = files_map[rel]
            fp = onnx_base_dir / rel
            if not fp.is_file():
                raise FileNotFoundError(f'Missing required ONNX head for Strict Conformal EEFP: {fp}')
            exp_bytes = int(meta['bytes'])
            exp_sha = str(meta['sha256']).lower()
            act_bytes = int(fp.stat().st_size)
            act_sha = _sha256_file(fp).lower()
            if act_bytes != exp_bytes or act_sha != exp_sha:
                raise ValueError(
                    f'ONNX head integrity mismatch BEFORE session creation ({rel}): '
                    f'bytes {act_bytes} vs {exp_bytes}, sha256 {act_sha} vs {exp_sha}'
                )
            verified[rel] = act_sha
    return verified


def conformal_pvalues(scores: np.ndarray, cal_scores_sorted: np.ndarray) -> np.ndarray:
    """Compute exact split-conformal p-values p(x) = (1 + #{s_cal >= s(x)}) / (n + 1)."""
    s = np.asarray(scores, dtype=np.float64)
    cal = np.asarray(cal_scores_sorted, dtype=np.float64)
    n = int(len(cal))
    if n == 0:
        return np.ones_like(s, dtype=np.float64)
    # cal is ascending; elements >= s(x) start at searchsorted(..., side='left')
    idx = np.searchsorted(cal, s, side='left')
    ge_count = n - idx
    return (1.0 + ge_count) / float(n + 1)


def statistical_reserved_count(window_size: int, eta: float = 0.10, delta: float = 0.05) -> int:
    """Finite-population Serfling-Hoeffding sample size for unbiased AT monitoring.

    Ensures the uniform random probe sample within a window of size N estimates
    the full-window alarm mass within +/- eta with confidence >= 1 - delta.
    """
    n = int(window_size)
    if n <= 0:
        return 0
    eta_f = max(1e-4, float(eta))
    delta_f = min(max(1e-9, float(delta)), 0.99)
    m0 = math.ceil(math.log(2.0 / delta_f) / (2.0 * eta_f * eta_f))
    if n <= 1:
        return n
    m = math.ceil((n * m0) / float(n + m0 - 1))
    return int(min(n, max(1, m)))


def consistency_to_uncertainty_score(y_hat: np.ndarray, p_agree: np.ndarray) -> np.ndarray:
    """Map binary tentative decision y_hat and agreement probability p_agree in [0, 1]
    onto monotone risk-exit score u in [0, 1]:
      - Confident normal  (y_hat=0, high p_agree) -> u near 0.0 (u <= tau_low)
      - Uncertain center  (low p_agree)           -> u near 0.5 (tau_low < u < tau_high)
      - Confident attack  (y_hat=1, high p_agree) -> u near 1.0 (u >= tau_high)
    """
    y = np.asarray(y_hat, dtype=bool)
    p = np.clip(np.asarray(p_agree, dtype=np.float64), 0.0, 1.0)
    return np.where(y, 0.5 * (1.0 + p), 0.5 * (1.0 - p))


def ltt_calibrate_two_thresholds(
    u_scores: np.ndarray,
    y_full: np.ndarray,
    allow_normal: np.ndarray,
    allow_attack: np.ndarray,
    epsilons,
    delta: float = 0.05,
):
    """Offline Learn-then-Test (Angelopoulos et al.) calibration of (tau_low, tau_high).

    Finds the valid (tau_low, tau_high) pair passing exact finite-sample binomial
    FWER control P(Binom(n_cal, eps) <= k_disagree) <= delta / |Lambda| that maximizes
    early-exit rate on the held-out calibration split.
    """
    from scipy.stats import binom  # lazy import: offline calibration only

    u = np.asarray(u_scores, dtype=np.float64)
    y3 = np.asarray(y_full, dtype=bool)
    ok_n = np.asarray(allow_normal, dtype=bool)
    ok_a = np.asarray(allow_attack, dtype=bool)
    n_cal = int(len(u))
    if n_cal == 0:
        raise ValueError('LTT calibration requires at least 1 calibration sample')

    # Include pure-normal-only (tau_high=2.0) and pure-attack-only (tau_low=-1.0) options
    low_cands = [-1.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    high_cands = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99, 0.995, 2.0]
    grid = []
    for tl in low_cands:
        for th in high_cands:
            if tl == -1.0 and th == 2.0:
                continue
            if tl < th:
                grid.append((float(tl), float(th)))
    m_tests = len(grid)
    alpha_fwer = float(delta) / float(m_tests)

    # Precompute masks & error counts for every candidate pair once
    precomputed = []
    for tl, th in grid:
        ex_n = ok_n & (u <= tl)
        ex_a = ok_a & (u >= th)
        ex = ex_n | ex_a
        ee_count = int(ex.sum())
        if ee_count == 0:
            continue
        # Joint consistency risk: exiting AND disagreeing with full Exit-3 decision
        disagree = int((ex_n & y3).sum() + (ex_a & (~y3)).sum())
        precomputed.append((tl, th, ee_count, disagree))

    table = {}
    for eps in [float(e) for e in epsilons]:
        best = None
        for tl, th, ee_count, disagree in precomputed:
            pval = float(binom.cdf(disagree, n_cal, eps))
            if pval <= alpha_fwer:
                # Maximize total early-exit count; break ties by smaller disagreement then smaller tau_low / larger tau_high
                cand_key = (ee_count, -disagree, th - tl)
                if best is None or cand_key > best[0]:
                    best = (cand_key, dict(
                        epsilon=eps,
                        delta=float(delta),
                        tau_low=tl,
                        tau_high=th,
                        p_value=pval,
                        alpha_fwer=alpha_fwer,
                        num_grid_tests=m_tests,
                        n_cal=n_cal,
                        cal_ee_count=ee_count,
                        cal_ee_rate=ee_count / float(n_cal),
                        cal_disagree_count=disagree,
                        cal_disagreement_rate=disagree / float(n_cal),
                        cal_conditional_disagreement_rate=disagree / float(max(1, ee_count)),
                        valid=True,
                    ))
        if best is not None:
            table[f'{eps:.4g}'] = best[1]
        else:
            # Safe abstention fallback: exit 0 packets so risk is trivially 0 <= eps
            table[f'{eps:.4g}'] = dict(
                epsilon=eps,
                delta=float(delta),
                tau_low=-1.0,
                tau_high=2.0,
                p_value=0.0,
                alpha_fwer=alpha_fwer,
                num_grid_tests=m_tests,
                n_cal=n_cal,
                cal_ee_count=0,
                cal_ee_rate=0.0,
                cal_disagree_count=0,
                cal_disagreement_rate=0.0,
                cal_conditional_disagreement_rate=0.0,
                valid=False,
            )
    return table


class ConformalEEFPPredictor:
    """Label-free Split-Conformal + LTT Early-Exit Predictor (Torch-free ONNX Runtime)."""

    def __init__(self, artifact_path=None, alpha=None, epsilon=None):
        default_path = RUNTIME_DIR / 'artifacts' / 'eefp_conformal.pkl'
        path = Path(artifact_path) if artifact_path is not None else default_path
        if not path.is_file():
            raise FileNotFoundError(f'Conformal EEFP artifact not found (no silent fallback): {path}')
        self.path = path
        self.manifest_sha256 = None
        self.verified_onnx_sha256 = {}
        is_default_path = (self.path.resolve() == default_path.resolve())
        is_strict_bundle = (not is_default_path) and (
            (self.path.parent / 'MANIFEST.json').is_file()
            or self.path.name == 'eefp_conformal_strict_pure_ai.pkl'
            or 'strict_pure_ai' in self.path.as_posix().lower()
        )
        if is_strict_bundle:
            # Verify pkl AND co-located ONNX heads against MANIFEST.json BEFORE unpickling / ORT session init.
            manifest, man_sha = _verify_strict_manifest_before_unpickle(self.path)
            verified_onnx = _verify_strict_onnx_heads(self.path.parent, manifest, get_precision())
            self.artifact = load_portable(path)
            if self.artifact.get('attack_labels_used', True):
                raise ValueError('ConformalEEFPPredictor refuses artifact trained with attack labels')
            self.artifact_version = str(self.artifact.get('version', ''))
            if self.artifact_version != str(manifest['version']):
                raise ValueError(
                    f'Strict Conformal EEFP version mismatch: pkl={self.artifact_version!r} '
                    f'vs MANIFEST.json={manifest["version"]!r}'
                )
            self.manifest_sha256 = man_sha
            self.verified_onnx_sha256 = verified_onnx
            onnx_base_dir = self.path.parent
        else:
            self.artifact = load_portable(path)
            if self.artifact.get('attack_labels_used', True):
                raise ValueError('ConformalEEFPPredictor refuses artifact trained with attack labels')
            if bool(self.artifact.get('strict_pure_ai_trained', False)):
                raise FileNotFoundError(
                    f'Strict Pure-AI Conformal EEFP artifact requires co-located MANIFEST.json next to {self.path} '
                    f'(no silent fallback)'
                )
            self.artifact_version = str(self.artifact.get('version', 'legacy_t3_conformal'))
            if is_default_path:
                onnx_base_dir = None
            else:
                sibling_models = self.path.parent / 'models'
                if not sibling_models.is_dir():
                    raise FileNotFoundError(
                        f'Conformal EEFP artifact requires co-located sibling models/ directory next to {self.path} '
                        f'(no silent fallback to default runtime/models/)'
                    )
                onnx_base_dir = self.path.parent

        self.alpha = float(self.artifact.get('default_alpha', 0.01) if alpha is None else alpha)
        self.epsilon = float(self.artifact.get('default_epsilon', 0.01) if epsilon is None else epsilon)
        self.delta = float(self.artifact.get('delta', 0.05))
        self.reserved_eta = float(self.artifact.get('reserved_eta', 0.10))

        self.center = np.asarray(self.artifact['feature_center'], dtype=np.float32)
        self.scale = np.asarray(self.artifact['feature_scale'], dtype=np.float32)
        self.cal_scores_1 = np.asarray(self.artifact['conformal_s_cal_exit1'], dtype=np.float64)
        self.ltt_table_1 = dict(self.artifact['ltt_table_exit1'])
        self.tau_low, self.tau_high = self._lookup_ltt_bounds(self.ltt_table_1, self.epsilon)
        # Keep compatibility aliases used elsewhere
        self.tau_normal = 1.0 - 2.0 * self.tau_low if self.tau_low >= 0 else 2.0
        self.tau_attack = 2.0 * self.tau_high - 1.0 if self.tau_high <= 1.0 else 2.0
        self.model = OnnxRunner('eefp_exit1_conformal', base_dir=onnx_base_dir)

        exit2_cfg = self.artifact.get('exit2')
        self.has_exit2 = exit2_cfg is not None
        if self.has_exit2:
            self.center_2 = np.asarray(exit2_cfg['feature_center'], dtype=np.float32)
            self.scale_2 = np.asarray(exit2_cfg['feature_scale'], dtype=np.float32)
            self.cal_scores_2 = np.asarray(exit2_cfg['conformal_s_cal_exit2'], dtype=np.float64)
            self.ltt_table_2 = dict(exit2_cfg['ltt_table_exit2'])
            self.use_history_2 = bool(exit2_cfg.get('use_history', True))
            self.tau_low_2, self.tau_high_2 = self._lookup_ltt_bounds(self.ltt_table_2, self.epsilon)
            self.tau_normal_2 = 1.0 - 2.0 * self.tau_low_2 if self.tau_low_2 >= 0 else 2.0
            self.tau_attack_2 = 2.0 * self.tau_high_2 - 1.0 if self.tau_high_2 <= 1.0 else 2.0
            self.model_2 = OnnxRunner('eefp_exit2_conformal', base_dir=onnx_base_dir)

    @staticmethod
    def _lookup_ltt_bounds(table: dict, eps: float):
        key = f'{float(eps):.4g}'
        if key in table:
            entry = table[key]
            return float(entry['tau_low']), float(entry['tau_high'])
        # Pick largest calibrated epsilon <= requested eps (conservative bound)
        cands = sorted(
            (float(v['epsilon']), float(v['tau_low']), float(v['tau_high']))
            for v in table.values()
        )
        valid_le = [c for c in cands if c[0] <= float(eps) + 1e-12]
        if valid_le:
            _, tl, th = valid_le[-1]
            return tl, th
        return -1.0, 2.0

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = (np.asarray(features, dtype=np.float32) - self.center) / self.scale
        x = np.clip(x, -20.0, 20.0)
        logits = self.model(x).ravel()
        return _sigmoid(logits)

    def predict_proba_exit2(self, features: np.ndarray) -> np.ndarray:
        if not self.has_exit2:
            raise RuntimeError('Loaded Conformal EEFP artifact does not contain Exit 2 head')
        x = (np.asarray(features, dtype=np.float32) - self.center_2) / self.scale_2
        x = np.clip(x, -20.0, 20.0)
        logits = self.model_2(x).ravel()
        return _sigmoid(logits)

    def decide_exit1(self, signals: dict, alpha=None, epsilon=None, **_unused):
        alp = self.alpha if alpha is None else float(alpha)
        eps = self.epsilon if epsilon is None else float(epsilon)
        tl, th = self._lookup_ltt_bounds(self.ltt_table_1, eps)

        p_agree = self.predict_proba(signals['features'])
        p_val = conformal_pvalues(signals['score_1'], self.cal_scores_1)
        y1 = np.asarray(signals['y1_hat'], dtype=bool)
        def_atk = np.asarray(signals['definite_attack'], dtype=bool)
        def_norm = np.asarray(signals['definite_normal'], dtype=bool)

        u = consistency_to_uncertainty_score(y1, p_agree)
        exit1_normal = (~y1) & (~def_atk) & ((p_val > alp) | def_norm) & (u <= tl)
        at_rescuable = (signals['core_allowed'] | signals.get('media_eligible', False)) & (~def_atk)
        exit1_attack = y1 & (~at_rescuable) & ((p_val <= alp) | def_atk) & (u >= th)
        exit1_mask = exit1_normal | exit1_attack

        return dict(
            p_exit=p_agree,
            p_val=p_val,
            u_score=u,
            tau_low=tl,
            tau_high=th,
            conformal_alpha=alp,
            conformal_epsilon=eps,
            exit1_mask=exit1_mask,
            exit1_normal=exit1_normal,
            exit1_attack=exit1_attack,
            y1_hat=y1,
            score_1=signals['score_1'],
        )

    def decide_exit2(self, exit2_signals: dict, definite_attack, exit3_rescuable, own_risk,
                     alpha=None, epsilon=None, **_unused):
        alp = self.alpha if alpha is None else float(alpha)
        eps = self.epsilon if epsilon is None else float(epsilon)
        tl2, th2 = self._lookup_ltt_bounds(self.ltt_table_2, eps)

        feats = exit2_signals['features_hist'] if self.use_history_2 else exit2_signals['features_local']
        p_agree2 = self.predict_proba_exit2(feats)
        p_val2 = conformal_pvalues(exit2_signals['score_2'], self.cal_scores_2)
        y2 = np.asarray(exit2_signals['y2_hat'], dtype=bool)
        def_atk = np.asarray(definite_attack, dtype=bool)
        ex3_res = np.asarray(exit3_rescuable, dtype=bool)
        own_r = np.asarray(own_risk, dtype=bool)
        normal_ok = np.asarray(exit2_signals.get('normal_ok', ~y2), dtype=bool)

        u2 = consistency_to_uncertainty_score(y2, p_agree2)
        exit2_normal = (~y2) & (~def_atk) & (~own_r) & ((p_val2 > alp) | normal_ok) & (u2 <= tl2)
        exit2_attack = y2 & (~ex3_res) & ((p_val2 <= alp) | def_atk) & (u2 >= th2)
        exit2_mask = exit2_normal | exit2_attack

        return dict(
            p_exit2=p_agree2,
            p_val2=p_val2,
            u_score_2=u2,
            tau_low_2=tl2,
            tau_high_2=th2,
            conformal_alpha=alp,
            conformal_epsilon=eps,
            exit2_mask=exit2_mask,
            exit2_normal=exit2_normal,
            exit2_attack=exit2_attack,
            y2_hat=y2,
            score_2=exit2_signals['score_2'],
        )
