"""Frozen GAN-VAE with bounded unlabeled statistical-reference adaptation.

Consolidated single implementation covering:
  - FinalIDS   (variant='conditional'): protected conditional MQTT cohort support
  - FinalIDSR2 (variant='r2'):          Exit-3 selection-bias guards (unbiased_mask + full_window_density)
  - FinalIDSR5 (variant='r5'):          original unmasked source-compatible reference baseline
"""
from collections import Counter, deque
import json
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors

from runtime.core.features import HERE, FEATURES, window_features
from runtime.core.model import BenignIDS, transform
from runtime.core.signatures import context_keys, keys
from runtime.drift.calibrate_windows import distance
from runtime.io.portable_io import load_portable


class FinalIDS:
    def __init__(self, seed=20261102, adaptation=True, policy='conditional', variant='conditional'):
        self.source = BenignIDS(HERE / 'artifacts' / 'runtime_bundle.pkl')
        self.gate = load_portable(HERE / 'artifacts' / 'admission.pkl')
        self.contexts = set(self.gate['contexts'])
        self.profiles = json.loads((HERE / 'window_profiles.json').read_text())['profiles']
        self.seed = seed
        self.adaptation = adaptation
        self.variant = variant
        self.window = 0
        self.last_id = -1
        self.active = None
        self.anchor = None
        self.generation = 0
        self.max_anchor_outlier_mass = .20
        self.policy = policy
        self.last_diagnostics = {}
        self.unbiased_mask = None
        self.full_window_density = None
        self.buffer = deque(maxlen=1000)
        self.last_cut = np.asarray(self.source.bundle['divisors']) * self.source.bundle['threshold']

    def _channels(self, state, x, mu, rec):
        d = mu - state['latent_center']
        maha = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', d, state['latent_precision'], d), 0))
        near = np.log1p(state['knn'].kneighbors(x[:, :56], return_distance=True)[0][:, 0])
        return np.c_[rec, maha, near]

    def _fit(self, x, mu, rec, core):
        lw = LedoitWolf().fit(mu[core])
        val, vec = np.linalg.eigh(lw.covariance_)
        val = np.maximum(val, max(1e-6, float(val.max()) * .01))
        state = dict(
            latent_center=lw.location_,
            latent_precision=(vec / val) @ vec.T,
            knn=NearestNeighbors(n_neighbors=1, algorithm='kd_tree', n_jobs=1).fit(np.unique(x[core, :56], axis=0)),
        )
        state['divisors'] = np.maximum(
            np.quantile(self._channels(state, x[core], mu[core], rec[core]), self.gate['quantile'], axis=0),
            [1e-5, 1e-3, .05],
        )
        return state

    def predict_records(self, raw, flow, direction, ids):
        return self.predict(window_features(raw, flow, direction), ids)

    def predict(self, raw, ids, core_allowed=None):
        raw = np.asarray(raw, np.float32)
        ids = list(ids)
        n = len(raw)
        b = self.source.bundle
        g = self.gate
        if raw.ndim != 2 or raw.shape[1] != len(FEATURES) or not 0 < n <= 1000 or len(ids) != n or not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError('Invalid feature batch')
        if ids[0] <= self.last_id or any(y <= x for x, y in zip(ids, ids[1:])):
            raise ValueError('Packet IDs must increase')

        self.window += 1
        self.last_id = ids[-1]
        x, mu, rec = self.source.embedding(raw)
        source_score = (self.source.channels(raw) / b['divisors']).max(1)
        violations = np.abs(raw[:, b['constant_indices']] - b['constant_values']) > 1e-6
        source_bad = violations.any(1)
        if not getattr(self.source, 'pure_ai', True):
            source_score[source_bad] = np.maximum(source_score[source_bad], b['threshold'] + 1.)
        source_pred = source_score > b['threshold']
        self.last_source_score = source_score.copy()

        ping = (raw[:, 42] == 1) & (raw[:, 34] == 1) & (raw[:, 35] == 0) & (raw[:, 55] == 0) & (raw[:, 37] == 1) & (raw[:, 36] == 0) & (raw[:, 12] == 2)
        for k, j in enumerate(b['constant_indices']):
            if j == 42 and float(ping.mean()) <= g['max_new_control_mass']:
                violations[ping, k] = False

        is_r5 = self.variant == 'r5'
        is_r2 = self.variant == 'r2'

        if is_r5:
            bad = violations.any(1)
            envelope = (raw[:, 0] <= g['frame_cap']) & (raw[:, 12] <= g['payload_cap']) & (raw[:, 36] <= g['mqtt_length_cap']) & (raw[:, 13] <= 65535)
            context = np.asarray([k in self.contexts for k in context_keys(raw, g['context_columns'])])
            eligible = context & envelope & ~bad
            external = np.ones(n, bool)
        elif is_r2:
            bad = violations.any(1)
            envelope = (raw[:, 0] <= g['frame_cap']) & (raw[:, 12] <= g['payload_cap']) & (raw[:, 36] <= g['mqtt_length_cap']) & (raw[:, 13] <= 65535)
            context = np.asarray([k in self.contexts for k in context_keys(raw, g['context_columns'])])
            eligible = context & envelope & ~bad
            external = np.ones(n, bool) if core_allowed is None else np.asarray(core_allowed, bool)
            if external.shape != (n,):
                raise ValueError('Invalid session core mask')
            eligible &= external
        else:
            external = np.ones(n, bool) if core_allowed is None else np.asarray(core_allowed, bool)
            if external.shape != (n,):
                raise ValueError('Invalid session core mask')
            conditional_mqtt = external.copy() if self.policy != 'legacy' else np.zeros(n, bool)
            for k, j in enumerate(b['constant_indices']):
                if j >= 24:
                    violations[conditional_mqtt, k] = False
            bad = violations.any(1)
            envelope = (raw[:, 0] <= g['frame_cap']) & (raw[:, 12] <= g['payload_cap']) & (raw[:, 36] <= g['mqtt_length_cap']) & (raw[:, 13] <= 65535)
            envelope[conditional_mqtt] = (raw[conditional_mqtt, 0] <= 65535) & (raw[conditional_mqtt, 12] <= 65535) & (raw[conditional_mqtt, 36] <= 65536) & (raw[conditional_mqtt, 13] <= 65535)
            context = np.asarray([k in self.contexts for k in context_keys(raw, g['context_columns'])])
            context[conditional_mqtt] = True
            eligible = context & envelope & ~bad
            eligible &= external

        point_keys = keys(raw[:, :56])
        fwd = self.full_window_density
        self.full_window_density = None
        if is_r2 and fwd is not None:
            full_counts, full_n = fwd
            min_cnt = max(2, int(np.ceil(g['minimum_frequency'] * full_n)))
            dense = eligible & np.asarray([full_counts.get(k, 0) >= min_cnt for k in point_keys])
        else:
            counts = Counter(k for k, ok in zip(point_keys, eligible) if ok)
            dense = eligible & np.asarray([counts[k] >= max(2, int(np.ceil(g['minimum_frequency'] * n))) for k in point_keys])

        denominator = n if (is_r5 or self.policy == 'legacy') else max(1, int(external.sum()))
        admitted_mass = float(eligible.sum() / denominator)
        admitted_dense_mass = float(dense.sum() / denominator)

        sizes = [int(k) for k in self.profiles if int(k) <= n]
        profile = str(max(sizes)) if sizes else None
        drift = distance(mu, b['runtime']['reference'], b['runtime']['center'], b['runtime']['scale']) if profile else None
        drift_threshold = self.profiles[profile]['threshold'] if profile else None
        alert = drift is not None and drift > drift_threshold

        reasons = []
        if float(ping.mean()) > g['max_new_control_mass']:
            reasons.append('excessive_new_control_mass')
        if admitted_mass < g['minimum_context_mass']:
            reasons.append('insufficient_source_compatible_mass')
        if admitted_dense_mass < g['minimum_dense_mass']:
            reasons.append('insufficient_dense_mass')
        if int(dense.sum()) < min(g['minimum_core_rows'], max(2, n // 2)):
            reasons.append('too_few_core_rows')

        anchor_mass = None
        if self.anchor is not None and not self.anchor['source_supported'] and (alert or profile is None):
            novel = np.asarray([k not in self.anchor['packet_keys'] for k in point_keys]) | bad | ~envelope
            anchor_pool = np.ones(n, bool) if (is_r5 or self.policy == 'legacy') else external
            anchor_mass = float(novel[anchor_pool].mean()) if anchor_pool.any() else 0.
            if anchor_mass > self.max_anchor_outlier_mass:
                reasons.append('protected_reference_outlier_budget_exceeded')

        umask = self.unbiased_mask
        self.unbiased_mask = None
        if is_r2 and umask is not None and len(umask) == n and umask.any():
            source_normal_mass = float((~source_pred[umask]).mean())
        else:
            source_normal_mass = float((~source_pred).mean())

        was_active = self.active is not None
        refreshed = False
        use = False
        reason = 'fixed_policy'
        frozen_target = False
        if self.adaptation:
            if source_normal_mass >= g['minimum_context_mass']:
                self.active = None
                self.anchor = None
                reason = 'source_supported_window'
            elif reasons:
                if self.anchor is not None and not self.anchor['source_supported']:
                    self.active = self.anchor
                    use = True
                    frozen_target = True
                    reason = 'reject_update_keep_frozen_target'
                else:
                    self.active = None
                    reason = 'reject_without_target_reference'
            elif profile and not alert:
                self.active = None
                self.anchor = None
                reason = 'source_distribution'
            elif profile and alert:
                self.active = self._fit(x, mu, rec, dense)
                self.active['packet_keys'] = {k for k, ok in zip(point_keys, dense) if ok}
                self.active['source_supported'] = float((~source_pred[dense]).mean()) >= g['minimum_context_mass']
                self.anchor = self.active
                self.generation += 1
                refreshed = True
                use = True
                reason = 'refresh_from_unlabeled_dense_buffer'
            elif self.active is not None and float((~source_pred).mean()) < g['minimum_context_mass']:
                use = True
                reason = 'partial_use_approved_reference'
            else:
                reason = 'partial_source_fallback'

        if use:
            score = (self._channels(self.active, x, mu, rec) / self.active['divisors']).max(1)
            if not getattr(self.source, 'pure_ai', True):
                score[bad | ~envelope] = np.maximum(score[bad | ~envelope], b['threshold'] + 1.)
            pred = score > b['threshold']
            div = self.active['divisors']
        else:
            score = source_score.copy()
            pred = source_pred.copy()
            div = b['divisors']

        cut = np.asarray(div) * b['threshold']
        cut_changed = not np.allclose(cut, self.last_cut, rtol=1e-6, atol=1e-8)
        self.last_cut = cut.copy()
        self.last_diagnostics = dict(
            core=dense.copy(),
            eligible=eligible.copy(),
            cuts=cut.copy(),
            state='target' if use else 'source',
            admissible_pool=int(external.sum()),
        )
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.window]))
        audit = rng.choice(n, min(25, n), False)
        rest = np.setdiff1d(np.arange(n), audit)
        uncertainty = rest[np.argsort(np.abs(score[rest] - b['threshold']))[:25]]
        selected = np.r_[audit, uncertainty]
        for j in selected:
            self.buffer.append(dict(
                packet_index=int(ids[j]), window=self.window,
                role='audit' if j in audit else 'uncertainty',
                source_attack=bool(source_pred[j]), model_attack=bool(pred[j]),
                score=float(score[j]), scalar_threshold=b['threshold'],
                reference_generation=self.generation, verdict='model_only_not_confirmed',
            ))

        out = dict(
            attack=pred, source_attack=source_pred, score=score, window=self.window,
            scalar_threshold=b['threshold'],
            effective_log_channel_thresholds=cut.tolist(),
            effective_raw_channel_thresholds=np.expm1(np.minimum(cut, 700)).tolist(),
            effective_thresholds_changed=bool(cut_changed),
            drift_score=drift, drift_threshold=drift_threshold, drift_alert=bool(alert),
            profile_packets=int(profile) if profile else None,
            reference_refreshed=refreshed, reference_generation=self.generation,
            adapted=use, rollback=was_active and self.active is None,
            target_reference_frozen=frozen_target, source_normal_mass=source_normal_mass,
            protected_reference_available=self.anchor is not None,
            previous_reference_outlier_mass=anchor_mass,
            max_previous_reference_outlier_mass=self.max_anchor_outlier_mass,
            decision_reason=reason, rejection_reasons=reasons,
            eligible_mass=float(eligible.mean()), dense_mass=float(dense.mean()),
            core_rows=int(dense.sum()), new_control_mass=float(ping.mean()),
            selected=len(selected), buffer_occupancy=len(self.buffer),
            network_weights_frozen=True, labels_or_reviewer_used=False,
            note='Reference fits current unlabeled buffer; scalar fixed, effective per-channel thresholds adapt. Pseudo-benign can be wrong.',
        )
        if not is_r5:
            out.update(
                session_core_excluded=int((~external).sum()),
                admissible_pool=int(external.sum()),
                conditional_eligible_mass=admitted_mass,
                conditional_dense_mass=admitted_dense_mass,
                policy=self.policy,
            )
        return out


class FinalIDSR2(FinalIDS):
    def __init__(self, seed=20261102, adaptation=True, policy='conditional'):
        super().__init__(seed=seed, adaptation=adaptation, policy=policy, variant='r2')


class FinalIDSR5(FinalIDS):
    def __init__(self, seed=20261102, adaptation=True):
        super().__init__(seed=seed, adaptation=adaptation, policy='legacy', variant='r5')

