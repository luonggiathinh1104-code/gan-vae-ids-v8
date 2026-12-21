"""Bounded incremental pseudo-reference bank, using current buffered data.

Bootstrap/admission are the R2 rules. This is transductive adaptation, not a
causal or independently verified benign reference. No truth enters the bank.
"""
from collections import Counter
import numpy as np
from runtime.drift.engine import FinalIDS
from runtime.drift.governed import GovernedIDS,InsufficientDiversity
from runtime.core.signatures import keys


class RobustReferenceIDS(GovernedIDS):
    def __init__(self,*args,**kwargs):
        kwargs.update(causal=False,balanced=True,historical=False)
        super().__init__(*args,**kwargs)
        self.context_risk=None;self.bank=[];self.previous_snapshot=None;self.initial_target_anchor=None
        self.max_bank_rows=1000;self.max_update_fraction=.125
        self.minimum_divisor_ratio=.5;self.maximum_divisor_ratio=2.
        self.max_center_step=1.;self.max_center_anchor=4.
        self.precision_step_bounds=(.5,2.);self.precision_anchor_bounds=(.25,4.)
        self.audit_stride=8;self.minimum_audit_rows=16
        self.generation_counter=0;self.total_rows_added=0;self.total_rows_replaced=0
        self.last_bank_event={};self._pending_bank=None;self._packet_ids=None

    def set_fit_context(self,sids,groups=None,own_risk=None):
        super().set_fit_context(sids,groups)
        self.context_risk=np.zeros(len(sids),bool) if own_risk is None else np.asarray(own_risk,bool).copy()

    @staticmethod
    def _precision_ratios(candidate,reference):
        vals,vecs=np.linalg.eigh(reference)
        inverse_sqrt=(vecs/np.sqrt(np.maximum(vals,1e-12)))@vecs.T
        return np.linalg.eigvalsh(inverse_sqrt@candidate@inverse_sqrt)

    def _geometry(self,candidate,incumbent):
        anchor=self.initial_target_anchor
        d=candidate['latent_center']-incumbent['latent_center']
        a=candidate['latent_center']-anchor['latent_center']
        step=float(np.sqrt(max(0.,d@incumbent['latent_precision']@d)))
        displacement=float(np.sqrt(max(0.,a@anchor['latent_precision']@a)))
        ratios=self._precision_ratios(candidate['latent_precision'],incumbent['latent_precision'])
        anchor_ratios=self._precision_ratios(candidate['latent_precision'],anchor['latent_precision'])
        ok=step<=self.max_center_step and displacement<=self.max_center_anchor and ratios.min()>=self.precision_step_bounds[0] and ratios.max()<=self.precision_step_bounds[1] and anchor_ratios.min()>=self.precision_anchor_bounds[0] and anchor_ratios.max()<=self.precision_anchor_bounds[1]
        return dict(accepted=bool(ok),center_step_mahalanobis=step,center_anchor_mahalanobis=displacement,
            precision_step_eigen_min=float(ratios.min()),precision_step_eigen_max=float(ratios.max()),
            precision_anchor_eigen_min=float(anchor_ratios.min()),precision_anchor_eigen_max=float(anchor_ratios.max()))

    def _make_rows(self,x,mu,rec,indices):
        return [dict(x=x[i].copy(),mu=mu[i].copy(),rec=float(rec[i]),raw=self._current_raw[i,:56].copy(),
            sid=str(self.context_sids[i]),group=str(self.context_groups[i]),packet_id=int(self._packet_ids[i]),window=self.window) for i in indices]

    def _replace(self,incoming):
        rows=list(self.bank);evicted=[];added=[]
        for row in incoming:
            sessions=[i for i,r in enumerate(rows) if r['sid']==row['sid']]
            groups=[i for i,r in enumerate(rows) if r['group']==row['group']]
            if len(sessions)>=self.max_session_rows:
                choices=[i for i in sessions if len(groups)<self.max_group_rows or i in groups]
            elif len(groups)>=self.max_group_rows:choices=groups
            else:choices=list(range(len(rows)))
            if not choices:continue
            victim=choices[0]
            evicted.append(rows.pop(victim)['packet_id']);rows.append(row);added.append(row['packet_id'])
        return rows,added,evicted

    def _fit(self,x,mu,rec,core):
        selected=self.balance(core);ix=np.flatnonzero(selected)
        sessions=len(np.unique(self.context_sids[selected])) if len(ix) else 0
        enough=len(ix)>=min(self.gate['minimum_core_rows'],max(2,len(core)//2)) and sessions>=self.minimum_sessions
        self.fit_checks=dict(raw_core_rows=int(core.sum()),balanced_rows=len(ix),sessions=sessions,
            session_cap=self.max_session_rows,group_cap=self.max_group_rows,accepted=bool(enough))
        if not enough:
            self.last_bank_event.update(action='insufficient_r2_diversity')
            raise InsufficientDiversity()
        bootstrap=not self.bank
        audit=np.asarray([],int)
        if bootstrap:
            rows=self._make_rows(x,mu,rec,ix);added=[r['packet_id'] for r in rows];evicted=[]
            candidate=FinalIDS._fit(self,x,mu,rec,selected)
        else:
            # Holdout membership is deterministic from current packet order.
            # Its IDs never overlap current update rows or an older bank.
            audit=ix[::self.audit_stride]
            audit_set=set(audit)
            train=np.asarray([i for i in ix if i not in audit_set],int)
            budget=max(1,int(np.floor(len(self.bank)*self.max_update_fraction)))
            chosen=train[np.linspace(0,len(train)-1,min(budget,len(train)),dtype=int)]
            rows,added,evicted=self._replace(self._make_rows(x,mu,rec,chosen))
            incumbent=self.active
            if len(audit)>=self.minimum_audit_rows and incumbent is not None:
                cuts=np.asarray(incumbent['divisors'])*self.source.bundle['threshold']
                masses=np.mean(self._channels(incumbent,x[audit],mu[audit],rec[audit])>cuts,axis=0)
                severe=masses>self.max_anchor_outlier_mass
                self.last_bank_event['audit_channel_outlier_mass']=masses.tolist()
                if severe.sum()>=2:
                    previous=self.previous_snapshot
                    if previous is not None:
                        state=previous['state'];previous_cuts=np.asarray(state['divisors'])*self.source.bundle['threshold']
                        previous_mass=np.mean(self._channels(state,x[audit],mu[audit],rec[audit])>previous_cuts,axis=0)
                        self.last_bank_event['previous_audit_channel_outlier_mass']=previous_mass.tolist()
                        if bool(np.all(previous_mass[severe]<=self.max_anchor_outlier_mass)):
                            self._pending_bank=list(previous['bank'])
                            self.last_bank_event.update(action='restore_previous_snapshot',restored_from_generation=previous['generation'],
                                added_packet_ids=[],evicted_packet_ids=[],audit_packet_ids=self._packet_ids[audit].astype(int).tolist())
                            return dict(state)
                    self.last_bank_event.update(action='multichannel_audit_reject_update',audit_packet_ids=self._packet_ids[audit].astype(int).tolist())
                    raise InsufficientDiversity()
            xx=np.asarray([r['x'] for r in rows]);mm=np.asarray([r['mu'] for r in rows]);rr=np.asarray([r['rec'] for r in rows])
            candidate=FinalIDS._fit(self,xx,mm,rr,np.ones(len(rows),bool))
            geometry=self._geometry(candidate,incumbent)
            self.last_bank_event['unbounded_geometry']=geometry
            if not geometry['accepted']:
                original_center=candidate['latent_center'].copy();original_precision=candidate['latent_precision'].copy()
                alpha=1.
                for _ in range(10):
                    alpha*=.5
                    candidate['latent_center']=incumbent['latent_center']+alpha*(original_center-incumbent['latent_center'])
                    candidate['latent_precision']=incumbent['latent_precision']+alpha*(original_precision-incumbent['latent_precision'])
                    geometry=self._geometry(candidate,incumbent)
                    if geometry['accepted']:break
                if not geometry['accepted']:
                    alpha=0.
                    candidate['latent_center']=incumbent['latent_center'].copy();candidate['latent_precision']=incumbent['latent_precision'].copy()
                    geometry=self._geometry(candidate,incumbent)
                self.last_bank_event['geometry_blend_fraction']=alpha
            else:self.last_bank_event['geometry_blend_fraction']=1.
            self.last_bank_event['geometry']=geometry
            # The geometry may have changed; calibrate the finalized scorer
            # on its bank before enforcing cumulative target-anchor bounds.
            candidate['divisors']=np.maximum(np.quantile(self._channels(candidate,xx,mm,rr),self.gate['quantile'],axis=0),[1e-5,1e-3,.05])
            initial=np.asarray(self.initial_target_anchor['divisors'])
            candidate['divisors']=np.clip(candidate['divisors'],initial*self.minimum_divisor_ratio,initial*self.maximum_divisor_ratio)
        candidate['fit_window']=self.window;candidate['fit_rows']=len(rows)
        candidate['balanced_packet_keys']={k for k in keys(np.asarray([r['raw'] for r in rows]))}
        self._pending_bank=rows
        self.last_bank_event.update(action='bootstrap_r2' if bootstrap else 'bounded_bank_update',
            added_packet_ids=added,evicted_packet_ids=evicted,audit_packet_ids=self._packet_ids[audit].astype(int).tolist(),
            replacement_budget=len(added) if bootstrap else max(1,int(np.floor(len(self.bank)*self.max_update_fraction))))
        return candidate

    def predict(self,raw,ids,core_allowed=None):
        ids=list(ids);n=len(raw)
        if self.context_sids is None or self.context_sids.shape!=(n,):raise ValueError('Robust reference requires session context')
        risk=self.context_risk
        if risk is None or risk.shape!=(n,):raise ValueError('Invalid robust risk context')
        external=np.ones(n,bool) if core_allowed is None else np.asarray(core_allowed,bool)
        if external.shape!=(n,):raise ValueError('Invalid robust admission mask')
        known=np.asarray([str(s) not in ('','unknown','None') and not str(s).startswith('other:') for s in self.context_sids])
        allowed=external&known&~risk
        self._packet_ids=np.asarray(ids);self._pending_bank=None
        self.last_bank_event=dict(action='no_update',quarantine=dict(uncertain_or_protocol=int((~external).sum()),
            unknown_session=int((~known).sum()),own_risk=int(risk.sum())),added_packet_ids=[],evicted_packet_ids=[],audit_packet_ids=[])
        old_state=self.active;old_bank=list(self.bank);old_generation=self.generation
        r=super().predict(raw,ids,allowed)
        if r['reference_refreshed'] and self._pending_bank is not None:
            action=self.last_bank_event['action']
            if action=='restore_previous_snapshot':
                self.generation=self.last_bank_event['restored_from_generation'];self.previous_snapshot=None
                r.update(rollback=True,reference_refreshed=False,decision_reason='robust_restore_previous_snapshot')
            else:
                if old_state is not None:self.previous_snapshot=dict(state=dict(old_state),bank=old_bank,generation=old_generation)
                self.generation_counter+=1;self.generation=self.generation_counter
                self.total_rows_added+=len(self.last_bank_event['added_packet_ids'])
                self.total_rows_replaced+=len(self.last_bank_event['evicted_packet_ids'])
            self.bank=self._pending_bank
            if self.initial_target_anchor is None:self.initial_target_anchor=dict(self.active)
            self.active['robust_generation']=self.generation
            r['reference_generation']=self.generation
        elif self.active is None and (r['source_normal_mass']>=self.gate['minimum_context_mass'] or r['decision_reason']=='source_distribution'):
            self.bank=[];self.previous_snapshot=None;self.initial_target_anchor=None
            self.last_bank_event['action']='source_return_clear_bank'
        counts=Counter(row['sid'] for row in self.bank);groups=Counter(row['group'] for row in self.bank)
        self.last_bank_event.update(bank_rows=len(self.bank),bank_sessions=len(counts),bank_groups=len(groups),
            max_bank_session_rows=max(counts.values(),default=0),max_bank_group_rows=max(groups.values(),default=0),
            lifetime_rows_added=self.total_rows_added,lifetime_rows_replaced=self.total_rows_replaced,
            snapshot_generation=self.previous_snapshot['generation'] if self.previous_snapshot is not None else None,
            active_generation=self.generation if self.active is not None else 0,transductive=True,pseudo_benign_only=True,labels_used=False,
            cumulative_divisor_bounds=[self.minimum_divisor_ratio,self.maximum_divisor_ratio])
        r['reference_bank']=dict(self.last_bank_event)
        r['robust_reference']=r['reference_bank']
        r['note']='Current buffered pseudo-reference with bounded incremental sample bank; not independently verified benign.'
        for row in list(self.buffer)[-r['selected']:]:row['reference_generation']=r['reference_generation']
        self._pending_bank=None;self._packet_ids=None;self._current_raw=None
        return r


class RobustReferenceV2IDS(RobustReferenceIDS):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.initial_anchor_fraction=.5
        self.anchor_packet_ids=set();self.initial_bank_packet_ids=set()
        self._anchor_skipped_ids=[]

    def _replace(self,incoming):
        rows=list(self.bank);evicted=[];added=[];self._anchor_skipped_ids=[]
        for row in incoming:
            sessions=[i for i,r in enumerate(rows) if r['sid']==row['sid']]
            groups=[i for i,r in enumerate(rows) if r['group']==row['group']]
            mutable=[i for i,r in enumerate(rows) if r['packet_id'] not in self.anchor_packet_ids]
            if len(sessions)>=self.max_session_rows:
                choices=[i for i in sessions if i in mutable and (len(groups)<self.max_group_rows or i in groups)]
            elif len(groups)>=self.max_group_rows:choices=[i for i in groups if i in mutable]
            else:choices=mutable
            if not choices:
                self._anchor_skipped_ids.append(row['packet_id']);continue
            evicted.append(rows.pop(choices[0])['packet_id'])
            rows.append(row);added.append(row['packet_id'])
        return rows,added,evicted

    def predict(self,raw,ids,core_allowed=None):
        self._anchor_skipped_ids=[]
        result=super().predict(raw,ids,core_allowed)
        event=result['reference_bank']
        if self.bank and not self.initial_bank_packet_ids:
            self.initial_bank_packet_ids={row['packet_id'] for row in self.bank}
            count=int(np.ceil(len(self.bank)*self.initial_anchor_fraction))
            chosen=np.linspace(0,len(self.bank)-1,count,dtype=int)
            self.anchor_packet_ids={self.bank[int(i)]['packet_id'] for i in chosen}
        elif not self.bank:
            self.anchor_packet_ids.clear();self.initial_bank_packet_ids.clear()
        present={row['packet_id'] for row in self.bank}
        protected=len(present&self.anchor_packet_ids)
        retained=len(present&self.initial_bank_packet_ids)
        event.update(initial_pseudo_anchor_fraction=self.initial_anchor_fraction,
            immutable_anchor_rows=protected,mutable_rows=len(self.bank)-protected,
            immutable_anchor_intact=self.anchor_packet_ids<=present,
            original_bank_rows_retained=retained,
            original_bank_retained_ratio=retained/max(1,len(self.initial_bank_packet_ids)),
            anchor_cap_skipped_packet_ids=list(self._anchor_skipped_ids),
            anchor_semantics='Initial pseudo-benign rows remain unverified; immutable half prevents total bank erosion only.')
        result['robust_reference']=event
        return result
