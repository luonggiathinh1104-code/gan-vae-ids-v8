"""Causal pseudo-reference lifecycle. Later data is not confirmed benign.

Fit W -> validate a later W -> score only subsequent W. Bounds and rollback
reduce exposure; valid coordinated sessions can still contaminate references.
"""
from collections import deque
import numpy as np
from runtime.drift.governed import GovernedIDSR2 as GovernedIDS
from runtime.core.model import transform


class LifecycleIDS(GovernedIDS):
    def __init__(self, *args, **kwargs):
        kwargs.update(causal=False, balanced=True, historical=False)
        super().__init__(*args, **kwargs)
        self.gate=dict(self.gate)
        # Fifteen-percent context rejection allowance; temporal validation,
        # session balance and risk freeze remain mandatory. Development policy.
        self.gate['minimum_context_mass']=.85
        self.pending_candidate = None
        self.deployed = None
        self.previous_deployed = None
        self.deployed_generation = 0
        self.lifecycle_generation_counter = 0
        self.freeze_until = 0
        self.candidate_ttl = 3
        self.freeze_windows = 3
        self.max_divisor_expansion = 1.25
        self.max_session_share = .25
        self.max_group_share = 1.0
        self.minimum_groups = 1
        self.context_risk = None
        self.lifecycle_events = deque(maxlen=128)
        self.population_ready=False

    def set_fit_context(self, sids, groups=None, own_risk=None):
        super().set_fit_context(sids, groups)
        self.context_risk = np.zeros(len(sids), bool) if own_risk is None else np.asarray(own_risk, bool).copy()

    def _propose(self, raw, ids, allowed):
        return super().predict(raw, ids, allowed)

    def _embedding(self, raw):
        return self.source.embedding(raw)

    def predict(self, raw, ids, core_allowed=None):
        raw = np.asarray(raw, np.float32)
        n = len(raw)
        if self.context_sids is None or self.context_sids.shape != (n,):
            raise ValueError('Lifecycle requires per-row session context')
        risk = self.context_risk
        if risk is None or risk.shape != (n,):
            raise ValueError('Lifecycle requires per-row risk context')
        external = np.ones(n, bool) if core_allowed is None else np.asarray(core_allowed, bool)
        if external.shape != (n,):
            raise ValueError('Invalid lifecycle admission mask')
        # Identified transport/packet groups can supply pseudo-reference rows
        # after source-context and density guards. Their identity is NOT a
        # verified session or benign label. Unknown-source alert union remains.
        known = np.asarray([str(s) not in ('', 'unknown', 'None') for s in self.context_sids])
        allowed = external & known & ~risk
        incumbent = self.deployed
        scored_generation = self.deployed_generation if incumbent is not None else 0
        prior_cut = self.last_cut.copy()
        # This score is fixed before candidate fit/validation/rollback below.
        score, div = self.score_state(incumbent, raw)
        enabled = self.adaptation
        frozen = self.window + 1 <= self.freeze_until
        self.adaptation = enabled and not frozen and not risk.any() and self.population_ready
        try:
            r = self._propose(raw, ids, allowed)
            proposed = self.active if r['reference_refreshed'] else None
        finally:
            self.adaptation = enabled
            self.active = incumbent
            self.anchor = incumbent
            self.generation = scored_generation
        selected = self.balance(self.last_diagnostics['core'] & allowed)
        sessions = len(np.unique(self.context_sids[selected])) if selected.any() else 0
        group_count = len(np.unique(self.context_groups[selected])) if selected.any() else 0
        session_counts = {str(s):int((selected & (self.context_sids == s)).sum()) for s in np.unique(self.context_sids[selected])}
        group_counts = {str(s):int((selected & (self.context_groups == s)).sum()) for s in np.unique(self.context_groups[selected])}
        maximum_session_share = max(session_counts.values(),default=0)/max(1,int(selected.sum()))
        maximum_group_share = max(group_counts.values(),default=0)/max(1,int(selected.sum()))
        concentration_ok = maximum_session_share <= self.max_session_share and maximum_group_share <= self.max_group_share
        enough = bool(selected.sum() >= min(self.gate['minimum_core_rows'], max(2, n//2)) and sessions >= self.minimum_sessions and group_count >= self.minimum_groups and concentration_ok)
        self.last_diagnostics['selected_core'] = selected.copy()
        admission = dict(eligible_rows=int(allowed.sum()), selected_rows=int(selected.sum()),
                         sessions=sessions, session_cap=self.max_session_rows, group_cap=self.max_group_rows,
                         groups=group_count, maximum_session_share=maximum_session_share,maximum_group_share=maximum_group_share,
                         session_share_cap=self.max_session_share,group_share_cap=self.max_group_share,
                         concentration_ok=concentration_ok, enough=enough,
                         unknown_excluded=int((~known).sum()), risk_excluded=int(risk.sum()),
                         session_counts=session_counts,group_counts=group_counts)
        action = 'no_candidate' if enough else 'insufficient_diversity_or_concentration'
        deployed_next = rolled_back = False
        age = self.window-self.pending_candidate['fit_window'] if self.pending_candidate is not None else None
        novelty = previous_novelty = None
        x = mu = rec = None
        if enough:
            x, mu, rec = self._embedding(raw)
        if not enabled:
            self.deployed = self.previous_deployed = self.pending_candidate = None
            action = 'adaptation_disabled'
        elif r['source_normal_mass'] >= self.gate['minimum_context_mass']:
            self.deployed = self.previous_deployed = self.pending_candidate = None
            action = 'source_return_for_next_window'
            rolled_back = incumbent is not None
        elif risk.any():
            self.pending_candidate = None
            self.freeze_until = max(self.freeze_until, self.window+self.freeze_windows)
            action = 'own_risk_freeze_updates'
        elif frozen:
            action = 'updates_frozen'
        else:
            if incumbent is not None and enough:
                ch = self._channels(incumbent, x[selected], mu[selected], rec[selected])
                novelty = float(np.mean(ch[:,2] > incumbent['divisors'][2]*4.))
                if novelty > self.max_anchor_outlier_mass:
                    if self.previous_deployed is not None:
                        old = self.previous_deployed
                        old_ch = self._channels(old, x[selected], mu[selected], rec[selected])
                        previous_novelty = float(np.mean(old_ch[:,2] > old['divisors'][2]*4.))
                    self.deployed = self.previous_deployed if previous_novelty is not None and previous_novelty <= self.max_anchor_outlier_mass else None
                    self.deployed_generation = self.deployed.get('lifecycle_generation', 0) if self.deployed is not None else 0
                    self.previous_deployed = None
                    self.pending_candidate = None
                    self.freeze_until = self.window+self.freeze_windows
                    rolled_back = True
                    action = 'novelty_rollback_for_next_window'
            if not rolled_back:
                pending = self.pending_candidate
                if pending is not None:
                    if age > self.candidate_ttl:
                        self.pending_candidate = None
                        action = 'candidate_expired'
                    elif enough and self.window > pending['fit_window']:
                        ch = self._channels(pending, x[selected], mu[selected], rec[selected])
                        outside = float(np.mean(ch[:,2] > pending['divisors'][2]*4.))
                        self.pending_candidate = None
                        if outside <= self.max_anchor_outlier_mass:
                            accepted = dict(pending)
                            cut = np.maximum(np.quantile(ch, self.gate['quantile'], axis=0, method='higher'), [1e-5, 1e-3, .05])
                            cut = np.minimum(cut, pending['divisors']*self.max_divisor_expansion)
                            if incumbent is not None:
                                cut = np.minimum(cut, incumbent['divisors']*self.max_divisor_expansion)
                            accepted['divisors'] = cut
                            accepted['validation_window'] = self.window
                            self.previous_deployed = incumbent
                            self.deployed = accepted
                            self.lifecycle_generation_counter += 1
                            self.deployed_generation = self.lifecycle_generation_counter
                            accepted['lifecycle_generation'] = self.deployed_generation
                            action = 'passed_later_pseudo_cohort'
                            deployed_next = True
                        else:
                            action = 'rejected_later_cohort_novelty'
                    else:
                        action = 'waiting_later_pseudo_cohort'
                elif proposed is not None and enough:
                    self.pending_candidate = dict(proposed)
                    self.pending_candidate['fit_window'] = self.window
                    action = 'candidate_quarantined'
        self.active = self.deployed
        self.anchor = self.deployed
        self.generation = self.deployed_generation if self.deployed is not None else 0
        cut = np.asarray(div)*r['scalar_threshold']
        self.last_cut = cut.copy()
        event = dict(action=action, scored_generation=scored_generation,
                     population_drift_ready=self.population_ready,
                     fit_window=incumbent.get('fit_window') if incumbent else None,
                     validation_window=incumbent.get('validation_window') if incumbent else None,
                     pending_fit_window=self.pending_candidate.get('fit_window') if self.pending_candidate else None,
                     candidate_age_windows=age, deployment_for_next_window=deployed_next,
                     rollback_for_next_window=rolled_back, frozen_until=self.freeze_until,
                     window=self.window, novelty_mass=novelty, previous_novelty_mass=previous_novelty,
                     admission=admission, pseudo_benign_only=True, labels_used=False)
        self.lifecycle_events.append(event)
        r.update(score=score, attack=score>r['scalar_threshold'], adapted=incumbent is not None,
                 reference_generation=scored_generation, reference_refreshed=deployed_next,
                 rollback=rolled_back, causal_reference=True, reference_lifecycle=event,
                 effective_log_channel_thresholds=cut.tolist(),
                 effective_raw_channel_thresholds=np.expm1(np.minimum(cut,700)).tolist(),
                 effective_thresholds_changed=not np.allclose(prior_cut,cut,rtol=1e-6,atol=1e-8),
                 scoring_fit_window=event['fit_window'], scoring_calibration_window=event['validation_window'],
                 decision_reason='lifecycle_prior_reference' if incumbent is not None else 'lifecycle_fixed_source',
                 target_reference_frozen=frozen or bool(risk.any()),
                 protected_reference_available=self.deployed is not None,
                 note='Prior-window statistical reference; later pseudo-cohort is unlabelled, not verified benign.')
        # Replace the proposer's audit scores with the actual causal decision.
        lookup={int(pid):i for i,pid in enumerate(ids)}
        for row in list(self.buffer)[-r['selected']:]:
            j=lookup[row['packet_index']]
            row.update(model_attack=bool(r['attack'][j]),score=float(score[j]),reference_generation=scored_generation)
        self._current_raw = None
        return r
