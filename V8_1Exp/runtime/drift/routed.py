"""Use protected statistics only for sessions carrying their own risk evidence.

Consolidated implementation providing RoutedIDS (default FinalIDS/GovernedIDS)
and RoutedIDSR2 (selection-bias-guarded FinalIDSR2/GovernedIDSR2).
"""
from collections import deque
import numpy as np

from runtime.drift.engine import FinalIDS as Conditional, FinalIDSR2, FinalIDSR5 as Original


class RoutedIDS:
    def __init__(self, seed=20261102, adaptation=True, cohort_bootstrap=False, coverage_check=False, governor=None, use_r2=False):
        self.base = Original(seed=seed, adaptation=adaptation)
        cond_cls = FinalIDSR2 if use_r2 else Conditional
        self.guard = cond_cls(seed=seed, adaptation=adaptation)
        self.source = self.base.source
        self.seed = seed
        self.adaptation = adaptation
        self.guard.source = self.source
        self.governor = governor
        if governor:
            from runtime.drift.governed import GovernedIDS, GovernedIDSR2
            gov_cls = GovernedIDSR2 if use_r2 else GovernedIDS
            causal = 'past' if governor in ['past', 'historical'] else governor == 'causal'
            self.guard = gov_cls(seed=seed, adaptation=adaptation, causal=causal, balanced=governor != 'past', historical=governor == 'historical')
            self.base = gov_cls(seed=seed, adaptation=adaptation, causal=causal, balanced=governor != 'past', historical=governor == 'historical', policy='legacy')
            self.guard.source = self.source
            self.base.source = self.source
            if governor == 'lifecycle':
                from runtime.drift.causal_reference import LifecycleIDS
                self.guard = LifecycleIDS(seed=seed, adaptation=adaptation)
                self.base = LifecycleIDS(seed=seed, adaptation=adaptation, policy='legacy')
                self.guard.source = self.source
                self.base.source = self.source
            if governor == 'robust':
                from runtime.drift.robust_reference import RobustReferenceV2IDS as RobustReferenceIDS
                self.guard = RobustReferenceIDS(seed=seed, adaptation=adaptation)
                self.base = RobustReferenceIDS(seed=seed, adaptation=adaptation, policy='legacy')
                self.guard.source = self.source
                self.base.source = self.source
        self.cohort_bootstrap = cohort_bootstrap
        self.cohort = None
        self.coverage_check = coverage_check
        self.trusted_target = False
        self.clean_coverage_windows = 0
        self.buffer = deque(maxlen=1000)
        self.window = 0
        self.context = None
        self.generation = 0
        self.physical_view = None
        self.preserve_unverified_source_alerts = False
        self.session_evidence = None

    def set_feature_views(self, physical):
        self.physical_view = np.asarray(physical, np.float32)

    def set_session_evidence(self, verified):
        self.session_evidence = np.asarray(verified, bool).copy()

    def set_window_context(self, sids, ages, clock, own_risk=None, cohort=None, groups=None):
        self.context = None if own_risk is None else np.asarray(own_risk, bool).copy()
        self.cohort = None if cohort is None else np.asarray(cohort, bool).copy()
        if self.governor:
            if self.governor in ['lifecycle', 'robust']:
                self.guard.set_fit_context(sids, groups, own_risk)
                self.base.set_fit_context(sids, groups, own_risk)
            else:
                self.guard.set_fit_context(sids, groups)
                self.base.set_fit_context(sids, groups)

    def predict(self, raw, ids, core_allowed=None):
        physical = raw if self.physical_view is None else self.physical_view
        self.physical_view = None
        if self.governor in ['lifecycle', 'robust']:
            base = self.base.predict(physical, ids, core_allowed)
        elif self.governor == 'causal':
            base = self.base.predict(physical, ids, self.cohort)
        else:
            base = self.base.predict(physical, ids)
        allowed = np.ones(len(ids), bool) if core_allowed is None else np.asarray(core_allowed, bool)
        if self.cohort_bootstrap and self.cohort is not None:
            allowed = allowed & self.cohort
        protected = self.guard.predict(raw, ids, allowed)
        n = len(ids)
        self.window += 1
        route = np.zeros(n, bool) if self.context is None else self.context
        if route.shape != (n,):
            raise ValueError('Invalid independent session evidence')
        bootstrap = np.zeros(n, bool)
        base_target = self.base.active is not None and not self.base.active.get('source_supported', False)
        protected_target = self.guard.active is not None and not self.guard.active.get('source_supported', False)
        if self.governor in ['causal', 'past', 'historical', 'lifecycle']:
            base_target = bool(base['adapted'])
            protected_target = bool(protected['adapted'])
        baseline_tail = None
        protected_tail = None
        coverage_ok = not base_target
        if self.cohort is not None and self.cohort.any():
            baseline_tail = float(base['attack'][self.cohort].mean())
            protected_tail = float(protected['attack'][self.cohort].mean())
            nominal_budget = 3. * (1. - self.guard.gate['quantile'])
            if self.coverage_check and baseline_tail > nominal_budget and protected_tail < baseline_tail:
                coverage_ok = True
        if self.cohort_bootstrap and self.cohort is not None and coverage_ok and protected_target:
            bootstrap = self.cohort
        risk_present = bool(self.context is not None and self.context.any())
        stable_reference_frozen = self.trusted_target and risk_present
        if stable_reference_frozen:
            bootstrap = np.zeros(n, bool)
        if not base_target:
            self.trusted_target = False
            self.clean_coverage_windows = 0
        elif not risk_present and baseline_tail is not None:
            budget = 3. * (1. - self.guard.gate['quantile'])
            if baseline_tail <= budget:
                self.clean_coverage_windows += 1
            else:
                self.clean_coverage_windows = 0
            if self.clean_coverage_windows >= 3:
                self.trusted_target = True
        route = route | bootstrap
        self.last_routed_mask = route.copy()
        self.last_scorer_generation = np.where(route, protected['reference_generation'], base['reference_generation'])
        score = np.where(route, protected['score'], base['score'])
        pred = np.where(route, protected['attack'], base['attack'])
        risk = np.zeros(n, bool) if self.context is None else self.context
        score[risk] = np.maximum(base['score'][risk], protected['score'][risk])
        pred[risk] = base['attack'][risk] | protected['attack'][risk]
        baseline_name = 'physical_reference' if self.governor else 'r5_reference'
        self.last_scorer_kind = np.asarray(np.where(route, 'protected_reference', baseline_name), dtype='<U24')
        self.last_scorer_kind[risk] = 'risk_model_union'
        self.last_scorer_generation[risk & (base['score'] >= protected['score'])] = base['reference_generation']
        source_union = np.zeros(n, bool)
        if self.preserve_unverified_source_alerts:
            if self.session_evidence is None or self.session_evidence.shape != (n,):
                raise ValueError('Session evidence is required for source preservation')
            source_union = ~self.session_evidence & base['source_attack']
            fixed = self.base.last_source_score
            self.last_scorer_generation[source_union & (fixed >= score)] = 0
            score[source_union] = np.maximum(score[source_union], fixed[source_union])
            pred[source_union] = True
            self.last_scorer_kind[source_union] = 'unverified_source_union'
        self.generation = self.guard.generation
        threshold = base['scalar_threshold']
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.window]))
        audit = rng.choice(n, min(25, n), False)
        rest = np.setdiff1d(np.arange(n), audit)
        selected = np.r_[audit, rest[np.argsort(np.abs(score[rest] - threshold))[:25]]]
        for j in selected:
            self.buffer.append(dict(
                packet_index=int(ids[j]), window=self.window,
                role='audit' if j in audit else 'uncertainty',
                source_attack=bool(base['source_attack'][j]), model_attack=bool(pred[j]),
                score=float(score[j]), scalar_threshold=threshold,
                reference_generation=self.generation, verdict='model_only_not_confirmed',
                scorer=str(self.last_scorer_kind[j]),
                baseline_attack=bool(base['attack'][j]), baseline_score=float(base['score'][j]),
                protected_attack=bool(protected['attack'][j]), protected_score=float(protected['score'][j]),
                model_rechecked=bool(route[j]), recheck_stage='within_current_packet_buffer',
                route_reason=(
                    'unverified_source_union' if source_union[j]
                    else 'own_session_risk' if self.context is not None and self.context[j]
                    else 'stable_cohort_coverage' if bootstrap[j]
                    else baseline_name
                ),
            ))
        result = dict(base)
        result.update(
            attack=pred, score=score, selected=len(selected), buffer_occupancy=len(self.buffer),
            policy='cohort_routed' if self.cohort_bootstrap else 'session_routed',
            protected_routed_packets=int(route.sum()),
            bootstrap_routed_packets=int(bootstrap.sum()),
            stable_cohort_packets=int(self.cohort.sum()) if self.cohort is not None else 0,
            cohort_coverage_check=self.coverage_check,
            baseline_cohort_alarm_mass=baseline_tail, protected_cohort_alarm_mass=protected_tail,
            prior_stable_reference_frozen=stable_reference_frozen, trusted_target_reference=self.trusted_target,
            protected_reference_generation=self.guard.generation,
            protected_reference_refreshed=protected['reference_refreshed'],
            protected_effective_thresholds=protected['effective_log_channel_thresholds'],
            protected_decision_reason=protected['decision_reason'],
            session_core_excluded=protected['session_core_excluded'],
            reference_governor=protected.get('reference_governor'),
            base_reference_governor=base.get('reference_governor'),
            causal_reference=self.governor in ['causal', 'past', 'historical', 'lifecycle'],
            protected_reference_lifecycle=protected.get('reference_lifecycle'),
            protected_reference_bank=protected.get('reference_bank'),
            protected_temporal_validation=protected.get('temporal_validation'),
            protected_scoring_fit_window=protected.get('scoring_fit_window'),
            protected_scoring_calibration_window=protected.get('scoring_calibration_window'),
            conditional_eligible_mass=protected['conditional_eligible_mass'],
            conditional_dense_mass=protected['conditional_dense_mass'],
            buffer_model_rechecked=sum(bool(route[j]) for j in selected),
            unverified_source_union_packets=int(source_union.sum()),
            model_switches=dict(alert_to_normal=int((base['attack'] & ~pred).sum()), normal_to_alert=int((~base['attack'] & pred).sum())),
            statistical_reference_timing='prior_windows' if self.governor == 'lifecycle' else 'buffered_transductive',
            note='Own session risk selects a statistical scorer, not a label. Both references share one frozen source neural checkpoint; reference timing is recorded separately.',
        )
        self.context = None
        self.cohort = None
        self.session_evidence = None
        return result


class RoutedIDSR2(RoutedIDS):
    def __init__(self, seed=20261102, adaptation=True, cohort_bootstrap=False, coverage_check=False, governor=None):
        super().__init__(seed=seed, adaptation=adaptation, cohort_bootstrap=cohort_bootstrap, coverage_check=coverage_check, governor=governor, use_r2=True)

