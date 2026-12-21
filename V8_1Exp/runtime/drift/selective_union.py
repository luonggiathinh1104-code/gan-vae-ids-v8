"""Union two complete R2 model routes, selectively excluding own-risk rows.

The original route retains its own references and coverage/routing history.
Only the alternate physical reference admission excludes its own risky rows.
Both decisions remain model decisions; the union can increase false alarms.
"""
from collections import deque
import numpy as np
from runtime.drift.governed import GovernedIDS
from runtime.drift.routed import RoutedIDS


class SelectivePhysicalIDS(GovernedIDS):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.own_risk_context=None

    def set_own_risk(self,own_risk):
        self.own_risk_context=None if own_risk is None else np.asarray(own_risk,bool).copy()

    def predict(self,raw,ids,core_allowed=None):
        risk=self.own_risk_context
        self.own_risk_context=None
        if risk is None:risk=np.zeros(len(raw),bool)
        if risk.shape!=(len(raw),):raise ValueError('Invalid selective physical risk context')
        # Match the isolated ~own_risk ablation. Unknown/protocol/known-session
        # masks do not change this physical branch's original R2 admission.
        return super().predict(raw,ids,~risk)


class SelectiveUnionIDS:
    def __init__(self,seed=20261102,adaptation=True):
        self.original=RoutedIDS(seed=seed,adaptation=adaptation,cohort_bootstrap=True,coverage_check=True,governor='bounded')
        self.alternate=RoutedIDS(seed=seed,adaptation=adaptation,cohort_bootstrap=True,coverage_check=True,governor='bounded')
        self.alternate.base=SelectivePhysicalIDS(seed=seed,adaptation=adaptation,causal=False,balanced=True,policy='legacy')
        self.source=self.original.source
        self.alternate.source=self.source
        for route in [self.original,self.alternate]:
            route.source=self.source;route.base.source=self.source;route.guard.source=self.source
        # Early probes read only the original R2 references and counters.
        self.base=self.original.base;self.guard=self.original.guard
        self.seed=seed;self.adaptation=adaptation;self.governor='bounded'
        self.buffer=deque(maxlen=1000);self.window=0;self.generation=0
        self.last_routed_mask=None;self.last_scorer_kind=None;self.last_scorer_generation=None

    @property
    def preserve_unverified_source_alerts(self):
        return self.original.preserve_unverified_source_alerts

    @preserve_unverified_source_alerts.setter
    def preserve_unverified_source_alerts(self,value):
        self.original.preserve_unverified_source_alerts=bool(value)
        self.alternate.preserve_unverified_source_alerts=bool(value)

    def set_feature_views(self,physical):
        self.original.set_feature_views(physical);self.alternate.set_feature_views(physical)

    def set_session_evidence(self,verified):
        self.original.set_session_evidence(verified);self.alternate.set_session_evidence(verified)

    def set_window_context(self,sids,ages,clock,own_risk=None,cohort=None,groups=None):
        self.original.set_window_context(sids,ages,clock,own_risk,cohort,groups)
        self.alternate.set_window_context(sids,ages,clock,own_risk,cohort,groups)
        self.alternate.base.set_own_risk(own_risk)

    def predict(self,raw,ids,core_allowed=None):
        ids=list(ids)
        original=self.original.predict(raw,ids,core_allowed)
        alternate=self.alternate.predict(raw,ids,core_allowed)
        if original['scalar_threshold']!=alternate['scalar_threshold']:
            raise ValueError('Union requires the same frozen-source scalar')
        score=np.maximum(original['score'],alternate['score'])
        attack=original['attack']|alternate['attack']
        alternate_wins=alternate['score']>original['score']
        self.last_routed_mask=np.where(alternate_wins,self.alternate.last_routed_mask,self.original.last_routed_mask)
        self.last_scorer_generation=np.where(alternate_wins,self.alternate.last_scorer_generation,self.original.last_scorer_generation)
        self.last_scorer_kind=self.original.last_scorer_kind.copy()
        self.last_scorer_kind[alternate_wins]='selective_model_union'
        self.window=self.original.window;self.generation=self.original.generation
        threshold=original['scalar_threshold'];n=len(ids)
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.window]))
        audit=rng.choice(n,min(25,n),False);rest=np.setdiff1d(np.arange(n),audit)
        selected=np.r_[audit,rest[np.argsort(np.abs(score[rest]-threshold))[:25]]]
        for j in selected:
            self.buffer.append(dict(packet_index=int(ids[j]),window=self.window,role='audit' if j in audit else 'uncertainty',
                source_attack=bool(original['source_attack'][j]),model_attack=bool(attack[j]),score=float(score[j]),
                scalar_threshold=threshold,reference_generation=int(self.last_scorer_generation[j]),verdict='model_only_not_confirmed',
                scorer=str(self.last_scorer_kind[j]),baseline_attack=bool(original['attack'][j]),baseline_score=float(original['score'][j]),
                protected_attack=bool(alternate['attack'][j]),protected_score=float(alternate['score'][j]),
                model_rechecked=True,recheck_stage='two_complete_r2_routes',
                route_reason='selective_model_union' if alternate_wins[j] else 'original_r2_route'))
        result=dict(original)
        result.update(attack=attack,score=score,selected=len(selected),buffer_occupancy=len(self.buffer),
            selective_union=dict(original_alerts=int(original['attack'].sum()),alternate_alerts=int(alternate['attack'].sum()),
                additional_model_alerts=int((~original['attack']&attack).sum()),suppressed_original_alerts=int((original['attack']&~attack).sum()),
                alternate_score_wins=int(alternate_wins.sum()),original_reference_generation=original['reference_generation'],
                alternate_reference_generation=alternate['reference_generation'],labels_used=False,one_shared_frozen_neural_object=True,
                original_route_state_preserved=True,early_reference_policy='original_r2_only'),
            note='Union of two complete R2 model decisions. Alternate physical fit excludes only own-risk rows. Buffered transductive references; no confirmed labels. Union can add false alarms.')
        return result
