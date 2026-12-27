"""Experimental bounded, fit/pseudo-validate/deploy statistical references.

Consolidated single implementation providing GovernedIDS (over FinalIDS) and
GovernedIDSR2 (over FinalIDSR2) via shared _GovernedMixin.
"""
from collections import deque
import numpy as np

from runtime.core.model import transform
from runtime.core.signatures import keys
from runtime.drift.engine import FinalIDS, FinalIDSR2


class InsufficientDiversity(Exception):
    pass


class _GovernedMixin:
    def __init__(self, *args, causal=False, balanced=True, historical=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.causal = causal
        self.balanced = balanced
        self.context_sids = None
        self.context_groups = None
        self.pending_candidate = None
        self.deployed = None
        self.deployed_generation = 0
        self.fit_checks = {}
        self.last_candidate = None
        self.max_session_rows = 128
        self.max_group_rows = 256
        self.minimum_sessions = 3
        self.historical = historical
        self.history = deque(maxlen=4)

    def set_fit_context(self, sids, groups=None):
        self.context_sids = np.asarray(sids)
        self.context_groups = np.asarray(groups if groups is not None else sids)

    def balance(self, core):
        ix = np.flatnonzero(core)
        if self.context_sids is None:
            return np.zeros(len(core), bool)
        take = []
        counts = {}
        for sid in np.unique(self.context_sids[ix]):
            group = ix[self.context_sids[ix] == sid]
            if len(group) > self.max_session_rows:
                group = group[np.linspace(0, len(group) - 1, self.max_session_rows, dtype=int)]
            take.extend(group.tolist())
        balanced = []
        for i in sorted(take):
            group = self.context_groups[i]
            if counts.get(group, 0) < self.max_group_rows:
                balanced.append(i)
                counts[group] = counts.get(group, 0) + 1
        out = np.zeros(len(core), bool)
        out[balanced] = True
        return out

    def _fit(self, x, mu, rec, core):
        selected = self.balance(core) if self.balanced else core.copy()
        sessions = len(np.unique(self.context_sids[selected])) if selected.any() else 0
        enough = not self.balanced or (
            int(selected.sum()) >= min(self.gate['minimum_core_rows'], max(2, len(core) // 2))
            and sessions >= self.minimum_sessions
        )
        self.fit_checks = dict(
            raw_core_rows=int(core.sum()), balanced_rows=int(selected.sum()),
            sessions=sessions, session_cap=self.max_session_rows,
            group_cap=self.max_group_rows, accepted=enough,
        )
        if not enough:
            raise InsufficientDiversity()
        if self.historical:
            self.history.append((x[selected].copy(), mu[selected].copy(), rec[selected].copy(), self._current_raw[selected, :56].copy()))
            xx = np.concatenate([r[0] for r in self.history])
            mm = np.concatenate([r[1] for r in self.history])
            rr = np.concatenate([r[2] for r in self.history])
            candidate = super()._fit(xx, mm, rr, np.ones(len(xx), bool))
            candidate['history_rows'] = len(xx)
            candidate['history_windows'] = len(self.history)
        else:
            candidate = super()._fit(x, mu, rec, selected)
        candidate['fit_window'] = self.window
        candidate['fit_rows'] = int(selected.sum())
        candidate['balanced_packet_keys'] = {k for k, ok in zip(keys(self._current_raw[:, :56]), selected) if ok}
        if self.historical:
            candidate['balanced_packet_keys'] = {k for r in self.history for k in keys(r[3])}
        return candidate

    def score_state(self, state, raw):
        b = self.source.bundle
        g = self.gate
        if state is None:
            return self.source.predict(raw)['score'], np.asarray(b['divisors'])
        x, mu, rec = self.source.embedding(raw)
        score = (self._channels(state, x, mu, rec) / state['divisors']).max(1)
        violations = np.abs(raw[:, b['constant_indices']] - b['constant_values']) > 1e-6
        ping = (raw[:, 42] == 1) & (raw[:, 34] == 1) & (raw[:, 35] == 0) & (raw[:, 55] == 0) & (raw[:, 37] == 1) & (raw[:, 36] == 0) & (raw[:, 12] == 2)
        if ping.mean() <= g['max_new_control_mass']:
            for k, j in enumerate(b['constant_indices']):
                if j == 42:
                    violations[ping, k] = False
        hard = violations.any(1) | (raw[:, 0] > g['frame_cap']) | (raw[:, 12] > g['payload_cap']) | (raw[:, 36] > g['mqtt_length_cap']) | (raw[:, 13] > 65535)
        if not getattr(self.source, 'pure_ai', True):
            score[hard] = np.maximum(score[hard], b['threshold'] + 1.)
        return score, state['divisors']

    def predict(self, raw, ids, core_allowed=None):
        self._current_raw = np.asarray(raw, np.float32)
        incumbent = self.active
        anchor = self.anchor
        generation = self.generation
        try:
            r = super().predict(raw, ids, core_allowed)
        except InsufficientDiversity:
            self.window -= 1
            self.last_id = ids[0] - 1
            enabled = self.adaptation
            self.adaptation = False
            r = super().predict(raw, ids, core_allowed)
            self.adaptation = enabled
            self.active = incumbent
            self.anchor = anchor
            self.generation = generation
            r.update(reference_refreshed=False, decision_reason='diversity_guard_rejected', reference_generation=generation)
            if incumbent is not None and not incumbent.get('source_supported', False):
                r['score'], div = self.score_state(incumbent, raw)
                r['attack'] = r['score'] > r['scalar_threshold']
                r['adapted'] = True
                r['effective_log_channel_thresholds'] = (div * r['scalar_threshold']).tolist()
        r['reference_governor'] = dict(self.fit_checks)
        if r['reference_refreshed'] and self.active is not None:
            self.active['packet_keys'] = self.active['balanced_packet_keys']
        if not self.causal:
            return r
        if self.causal == 'past':
            state = incumbent if incumbent is not None and not incumbent.get('source_supported', False) else None
            if r['source_normal_mass'] >= self.gate['minimum_context_mass']:
                state = None
            score, div = self.score_state(state, raw)
            cut = np.asarray(div) * r['scalar_threshold']
            old = getattr(self, 'last_scored_cut', np.asarray(self.source.bundle['divisors']) * r['scalar_threshold'])
            r.update(
                score=score, attack=score > r['scalar_threshold'], adapted=state is not None,
                causal_reference=True, reference_generation=generation if state is not None else 0,
                effective_log_channel_thresholds=cut.tolist(),
                effective_raw_channel_thresholds=np.expm1(np.minimum(cut, 700)).tolist(),
                effective_thresholds_changed=not np.allclose(old, cut),
                scoring_fit_window=state.get('fit_window') if state else None,
                scoring_calibration_window=state.get('fit_window') if state else None,
                output_window=self.window, temporal_validation='past_fit_and_calibration_same_window',
                decision_reason='past_reference' if state else 'fixed_source_reference',
            )
            self.last_scored_cut = cut.copy()
            self._current_raw = None
            return r

        b = self.source.bundle
        g = self.gate
        x, mu, rec = self.source.embedding(raw)
        state = self.deployed
        scoring_generation = self.deployed_generation
        if state is None:
            source = self.source.predict(raw)
            score = source['score']
            pred = source['attack']
            div = b['divisors']
        else:
            score = (self._channels(state, x, mu, rec) / state['divisors']).max(1)
            hard = (np.abs(raw[:, b['constant_indices']] - b['constant_values']) > 1e-6).any(1)
            ping = (raw[:, 42] == 1) & (raw[:, 34] == 1) & (raw[:, 35] == 0) & (raw[:, 55] == 0) & (raw[:, 37] == 1) & (raw[:, 36] == 0) & (raw[:, 12] == 2)
            if ping.mean() <= g['max_new_control_mass']:
                other = [i for i in b['constant_indices'] if i != 42]
                hard[ping] = (np.abs(raw[ping][:, other] - b['constant_values'][np.asarray(b['constant_indices']) != 42]) > 1e-6).any(1)
            hard |= (raw[:, 0] > g['frame_cap']) | (raw[:, 12] > g['payload_cap']) | (raw[:, 36] > g['mqtt_length_cap']) | (raw[:, 13] > 65535)
            if not getattr(self.source, 'pure_ai', True):
                score[hard] = np.maximum(score[hard], b['threshold'] + 1.)
            pred = score > b['threshold']
            div = state['divisors']

        status = 'no_pending_candidate'
        new_deployed = None
        mask = self.balance(self.last_diagnostics['core'])
        if self.pending_candidate is not None and mask.sum() >= min(g['minimum_core_rows'], max(2, len(raw) // 2)):
            cand = self.pending_candidate
            ch = self._channels(cand, x[mask], mu[mask], rec[mask])
            outside = float(np.mean(ch[:, 2] > cand['divisors'][2] * 4.))
            if outside <= self.max_anchor_outlier_mass:
                new_deployed = dict(cand)
                proposed = np.maximum(np.quantile(ch, g['quantile'], axis=0, method='higher'), [1e-5, 1e-3, .05])
                new_deployed['divisors'] = np.minimum(proposed, cand['divisors'] * 1.25)
                new_deployed['calibration_window'] = self.window
                status = 'passed_later_pseudo_cohort'
            else:
                status = 'rejected_later_cohort_novelty'
            self.pending_candidate = None

        source_return = r['source_normal_mass'] >= g['minimum_context_mass']
        if source_return:
            self.deployed = None
            self.pending_candidate = None
            status = 'source_return_reset_for_next_window'
        else:
            if new_deployed is not None:
                self.deployed = new_deployed
                self.deployed_generation += 1
            if r['reference_refreshed']:
                self.pending_candidate = dict(self.active)

        r.update(
            attack=pred, score=score, adapted=state is not None, reference_generation=scoring_generation,
            effective_log_channel_thresholds=(np.asarray(div) * b['threshold']).tolist(),
            effective_raw_channel_thresholds=np.expm1(np.minimum(np.asarray(div) * b['threshold'], 700)).tolist(),
            causal_reference=True,
            scoring_fit_window=state.get('fit_window') if state else None,
            scoring_calibration_window=state.get('calibration_window') if state else None,
            output_window=self.window, temporal_validation=status,
            reference_refreshed=new_deployed is not None,
            decision_reason='past_reference' if state else 'past_source_fallback',
        )
        self._current_raw = None
        return r


class GovernedIDS(_GovernedMixin, FinalIDS):
    pass


class GovernedIDSR2(_GovernedMixin, FinalIDSR2):
    pass

