import json
from runtime.paths import RUNTIME_DIR
"""Keep complete R2 state intact; alternate score only admitted new cohorts."""
from collections import deque
import numpy as np
from runtime.drift.routed import RoutedIDSR2 as R2
from runtime.drift.routed import RoutedIDS as Extended

class MidstreamIDS:
    def __init__(self,adaptation=True,seed=20261102):
        self.original=R2(seed=seed,adaptation=adaptation,cohort_bootstrap=True,coverage_check=True,governor='lifecycle')
        self.extended=Extended(seed=seed,adaptation=adaptation,cohort_bootstrap=True,coverage_check=True,governor='lifecycle')
        self.source=self.original.source
        for route in [self.original,self.extended]:
            route.source=self.source;route.base.source=self.source;route.guard.source=self.source
        self.base=self.original.base;self.guard=self.original.guard;self.governor='lifecycle'
        self.window=0;self.generation=0;self.seed=seed;self.adaptation=adaptation;self.buffer=deque(maxlen=1000)
        self.admission=None;self.known=None;self.own=None
        self.control_publishers=None
        self.control_calibration=ControlCalibration()
        from runtime.protocol.protocol_reference import ProtocolReference
        self.protocol_reference=ProtocolReference();self.protocol_mask=None
        self.physical_for_close=None
    @property
    def preserve_unverified_source_alerts(self):return self.original.preserve_unverified_source_alerts
    @preserve_unverified_source_alerts.setter
    def preserve_unverified_source_alerts(self,value):
        self.original.preserve_unverified_source_alerts=value;self.extended.preserve_unverified_source_alerts=value
    def set_admission_context(self,legacy,transport):self.admission=(np.asarray(legacy,bool),np.asarray(transport,bool))
    def set_feature_views(self,physical):
        self.physical_for_close=np.asarray(physical,np.float32).copy()
        self.original.set_feature_views(physical);self.extended.set_feature_views(physical)
    def set_session_evidence(self,known):self.known=np.asarray(known,bool)
    def set_control_publishers(self,mask):self.control_publishers=np.asarray(mask,bool)
    def set_protocol_context(self,mask):self.protocol_mask=np.asarray(mask,bool)
    def set_window_context(self,sids,ages,clock,own_risk=None,cohort=None,groups=None):
        legacy,transport=self.admission
        oldids=[('other:'+s.split(':')[1]) if t else s for s,t in zip(sids,transport)]
        oldgroups=[oldids[i] if t else groups[i] for i,t in enumerate(transport)]
        self.original.set_window_context(oldids,ages,clock,own_risk,legacy,oldgroups)
        self.extended.set_window_context(sids,ages,clock,own_risk,cohort,groups)
        self.original.set_session_evidence(self.known&~transport)
        self.extended.set_session_evidence(self.known)
        self.new_mask=np.asarray(cohort,bool)&~legacy
        self.own=np.zeros(len(sids),bool) if own_risk is None else np.asarray(own_risk,bool)
        self.control_sids=np.asarray(sids);self.control_groups=np.asarray(groups if groups is not None else sids)
    def predict(self,raw,ids,core_allowed=None):
        a=self.original.predict(raw,ids,core_allowed);b=self.extended.predict(raw,ids,core_allowed)
        use=self.new_mask.copy() if self.adaptation else np.zeros(len(ids),bool)
        score=np.where(use,b['score'],a['score']);pred=np.where(use,b['attack'],a['attack'])
        # Positive session-risk cannot weaken the original R2 model decision.
        score[self.own]=np.maximum(score[self.own],a['score'][self.own]);pred[self.own]|=a['attack'][self.own]
        publishers=np.zeros(len(ids),bool) if self.control_publishers is None else self.control_publishers.copy()
        self.control_publishers=None
        support=publishers&self.own&(self.original.base.last_source_score>a['scalar_threshold'])&(self.original.guard.last_source_score>a['scalar_threshold'])
        groups={}
        for j in np.flatnonzero(support):groups.setdefault(self.control_groups[j],set()).add(self.control_sids[j])
        supported={sid for group,sids in groups.items() if len(sids)>=self.control_calibration.minimum_support_sessions for sid in sids}
        contextual=self.own&np.asarray([sid in supported for sid in self.control_sids])
        support_count={sid:len(sids) for _,sids in groups.items() for sid in sids}
        # Bounded context weight: at least twice the source-calibrated repeat
        # support, still requiring THIS packet's own frozen-source score to
        # cross its conditional class cutoff. Never assign a connection label.
        if getattr(self.source, 'pure_ai', True):
            weight=np.ones(len(ids))
            controls=np.zeros(len(ids))
            eligible=np.zeros(len(ids),bool)
            control_use=np.zeros(len(ids),bool)
            newly_positive=np.zeros(len(ids),bool)
        else:
            weight=np.asarray([1.10 if support_count.get(sid,0)>=2*self.control_calibration.minimum_support_sessions else 1. for sid in self.control_sids])
            controls,eligible=self.control_calibration.score(raw,self.original.base.last_source_score,contextual,a['scalar_threshold'],weight)
            control_use=eligible&(controls>score)
            newly_positive=control_use&(controls>a['scalar_threshold'])&~pred
            score[control_use]=controls[control_use];pred|=score>a['scalar_threshold']
        self.last_routed_mask=use
        self.last_scorer_kind=np.where(use,'midstream_reference',self.original.last_scorer_kind).astype('<U32')
        self.last_scorer_generation=np.where(use,self.extended.last_scorer_generation,self.original.last_scorer_generation)
        self.last_scorer_kind[control_use]='risk_control_calibrated'
        self.last_scorer_generation[control_use]=0
        # Conditional feature invariance for empty FIN+ACK+PSH. No packet
        # rewrite or fabricated DISCONNECT; require own source-normal PUBLISH.
        strict_pure_ai=bool(getattr(self,'strict_pure_ai',True))
        if strict_pure_ai:
            ci=np.empty(0,int)
            close_used=np.zeros(len(ids),bool)
            protocol_mask=np.zeros(len(ids),bool)
            self.physical_for_close=None
            self.protocol_mask=None
            protocol_scoring_generation=self.protocol_reference.generation
            pu=np.zeros(len(ids),bool)
            ps=np.full(len(ids),np.inf)
            protocol_suppress=np.zeros(len(ids),bool)
        else:
            quiet=publishers&self.own&(self.original.base.last_source_score<=a['scalar_threshold'])&(self.original.guard.last_source_score<=a['scalar_threshold'])&(np.asarray(raw)[:,35]==0)&(np.asarray(raw)[:,55]==0)
            qgroups={}
            for j in np.flatnonzero(quiet):qgroups.setdefault(self.control_groups[j],set()).add(self.control_sids[j])
            qsids={sid for _,sids in qgroups.items() if len(sids)>=self.control_calibration.minimum_support_sessions for sid in sids}
            physical=np.asarray(raw) if self.physical_for_close is None else self.physical_for_close;self.physical_for_close=None
            close=(physical[:,6]>0)&(physical[:,12]==0)&(physical[:,14]>0)&(physical[:,15]==0)&(physical[:,16]==0)&(physical[:,17]>0)&(physical[:,18]>0)&self.own&np.asarray([s in qsids for s in self.control_sids])
            ci=np.flatnonzero(close);close_used=np.zeros(len(ids),bool)
            if len(ci):
                view=physical[ci].copy();view[:,17]=0
                cs=self.source.predict(view)['score'];accepted=cs<=self.control_calibration.profile['classes']['fin']['cut'];chosen_close=ci[accepted]
                score[chosen_close]=cs[accepted];pred[chosen_close]=False;close_used[chosen_close]=True
                self.last_scorer_kind[chosen_close]='empty_push_source';self.last_scorer_generation[chosen_close]=0
            protocol_mask=np.zeros(len(ids),bool) if self.protocol_mask is None or not self.adaptation else self.protocol_mask&~self.own
            self.protocol_mask=None
            protocol_scoring_generation=self.protocol_reference.generation
            ps,pu=self.protocol_reference.predict(self.source,raw,protocol_mask)
            protocol_suppress=pu&pred&(ps<=a['scalar_threshold']) if self.adaptation else np.zeros(len(ids),bool)
            score[protocol_suppress]=ps[protocol_suppress];pred[protocol_suppress]=False
            self.last_scorer_kind[protocol_suppress]='rtp_prior_reference';self.last_scorer_generation[protocol_suppress]=self.protocol_reference.generation
        self.last_routed_mask|=protocol_suppress|close_used
        self.window=self.original.window;self.generation=self.original.generation
        n=len(ids);tau=a['scalar_threshold'];rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.window]))
        audit=rng.choice(n,min(25,n),False);rest=np.setdiff1d(np.arange(n),audit);chosen=np.r_[audit,rest[np.argsort(np.abs(score[rest]-tau))[:25]]]
        for j in chosen:self.buffer.append(dict(packet_index=int(ids[j]),window=self.window,role='audit' if j in audit else 'uncertainty',
            model_attack=bool(pred[j]),score=float(score[j]),source_attack=bool(a['source_attack'][j]),scalar_threshold=tau,
            reference_generation=int(self.last_scorer_generation[j]),verdict='model_only_not_confirmed',scorer=str(self.last_scorer_kind[j]),
            original_attack=bool(a['attack'][j]),original_score=float(a['score'][j]),extended_attack=bool(b['attack'][j]),extended_score=float(b['score'][j])))
        result=dict(a);result.update(attack=pred,score=score,selected=len(chosen),buffer_occupancy=len(self.buffer),
            midstream_route_packets=int(use.sum()),midstream_reference_updates=b['protected_reference_refreshed'],
            midstream_reference_generation=b['protected_reference_generation'],midstream_decision=b['protected_decision_reason'],
            original_route_preserved=True,one_frozen_neural_object=True)
        result.update(control_calibrated_packets=int(control_use.sum()),control_new_alerts=int(newly_positive.sum()),
            control_calibration_quantile=.95,control_calibration_source_only=True,
            control_supported_sessions=len(supported),control_minimum_support_sessions=self.control_calibration.minimum_support_sessions,
            control_payload_support_required=True)
        result.update(control_context_weight_cap=1.10,control_context_weighted_packets=int((eligible&(weight>1)).sum()))
        result.update(protocol_reference_packets=int(pu.sum()),protocol_candidate_packets=int(protocol_mask.sum()),protocol_reference_generation=self.protocol_reference.generation,protocol_timing='prior_completed_windows')
        result['protocol_suppressed_packets']=int(protocol_suppress.sum())
        result['protocol_scoring_generation']=protocol_scoring_generation
        result['protocol_installed_log_channel_cuts']=(self.protocol_reference.active['divisors']*tau).tolist() if self.protocol_reference.active is not None else None
        result.update(empty_push_rechecked=int(len(ci)),empty_push_source_normal=int(close_used.sum()),empty_push_physical_packets_unchanged=True,empty_push_source_normal_cut=self.control_calibration.profile['classes']['fin']['cut'])
        return result


def control_types(raw):
 x=np.asarray(raw);out=np.full(len(x),'',dtype='<U12');empty=x[:,12]==0
 out[empty&(x[:,18]>0)&(x[:,15]==0)&(x[:,14]==0)&(x[:,16]==0)]='ack'
 out[empty&(x[:,18]>0)&(x[:,15]>0)]='synack'
 out[empty&(x[:,14]>0)]='fin'
 out[empty&(x[:,16]>0)]='rst'
 out[(x[:,39]>0)&(x[:,35]==0)]='connack'
 return out

class ControlCalibration:
 def __init__(self):
  self.profile=json.loads((RUNTIME_DIR/'control_profile.json').read_text())
  self.minimum_support_sessions=json.loads((RUNTIME_DIR/'behavior_profile.json').read_text())['minimum_repeated_sessions']
 def score(self,raw,source_scores,own_risk,threshold,context_weight=None):
  kinds=control_types(raw);out=np.zeros(len(raw));allowed=np.zeros(len(raw),bool)
  weight=np.ones(len(raw)) if context_weight is None else np.clip(np.asarray(context_weight,float),1.,1.10)
  for k,p in self.profile['classes'].items():
   mask=(kinds==k)&np.asarray(own_risk,bool)
   allowed|=mask;out[mask]=np.asarray(source_scores)[mask]/p['cut']*threshold*weight[mask]
  return out,allowed
