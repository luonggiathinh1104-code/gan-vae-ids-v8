"""Past-window fit -> later-window calibration -> future-window deployment.

Pseudo-benign validation is not true-label verification. Frozen R5 provides
the fallback until this additional reference has passed its temporal gates.
"""
from collections import deque
import numpy as np
import torch
from engine import FinalIDS as Conditional
from engine_r5 import FinalIDS as Original
from model import transform
from signatures import keys


class TemporalIDS:
    def __init__(self,seed=20261102,adaptation=True,balanced=True):
        self.guard=Conditional(seed=seed,adaptation=adaptation)
        self.base=Original(seed=seed,adaptation=adaptation)
        self.source=self.guard.source;self.seed=seed;self.adaptation=adaptation;self.balanced=balanced
        self.pending=None;self.ready=None;self.active=None;self.window=0;self.generation=0
        self.buffer=deque(maxlen=1000);self.context=None;self.last_cut=self.guard.last_cut.copy()

    def set_window_context(self,sids,ages,clock,own_risk=None,cohort=None):
        self.context=(np.asarray(sids),np.asarray(ages),float(clock))

    def _balance(self,core):
        use=np.flatnonzero(core)
        if not self.balanced:return use
        sids=self.context[0];groups=np.unique(sids[use]);chosen=[]
        # A full1000packet window cannot be dominated by one persistent
        # session. Existing core minimum and independent-session floor apply.
        cap=128
        for sid in groups:
            group=use[sids[use]==sid]
            if len(group)>cap:group=group[np.linspace(0,len(group)-1,cap,dtype=int)]
            chosen.extend(group.tolist())
        return np.asarray(sorted(chosen),int)

    def predict(self,raw,ids,core_allowed=None):
        raw=np.asarray(raw,np.float32);n=len(raw);self.window+=1
        if self.context is None:self.context=(np.asarray(['unknown']*n),np.zeros(n),float(self.window))
        promoted=False
        if self.ready is not None:
            self.active=self.ready;self.ready=None;self.generation+=1;promoted=True
        baseline=self.base.predict(raw,ids)
        r=self.guard.predict(raw,ids,core_allowed)
        b=self.source.bundle;g=self.guard.gate;x=transform(raw,b['normalizer'])
        with torch.inference_mode():
            t=torch.from_numpy(x);mu=self.source.vae.mu(self.source.vae.encoder(t));rec=np.log1p((self.source.vae.decoder(mu)-t).square().mean(1).numpy());mu=mu.numpy()
        core=self.guard.last_diagnostics['core'];chosen=self._balance(core)
        enough=len(chosen)>=min(g['minimum_core_rows'],max(2,n//2)) and len(np.unique(self.context[0][chosen]))>=3
        validation='none';pending=self.pending
        if pending is not None and enough and self.adaptation:
            channels=self.guard._channels(pending,x[chosen],mu[chosen],rec[chosen])
            outside=np.mean(channels[:,2]>pending['divisors'][2]*4.)
            if outside<=self.guard.max_anchor_outlier_mass:
                calibrated=dict(pending)
                calibrated['divisors']=np.maximum(np.quantile(channels,g['quantile'],axis=0,method='higher'),[1e-5,1e-3,.05])
                calibrated['calibration_window']=self.window;calibrated['calibration_rows']=len(chosen)
                self.ready=calibrated;validation='passed_pseudo_benign_temporal_holdout'
            else:validation='rejected_template_shift'
            self.pending=None
        source_supported=r['source_normal_mass']>=g['minimum_context_mass']
        if source_supported:
            self.active=None;self.pending=None;self.ready=None
        elif r['reference_refreshed'] and enough and self.adaptation:
            mask=np.zeros(n,bool);mask[chosen]=True
            state=self.guard._fit(x,mu,rec,mask)
            state['fit_window']=self.window;state['fit_rows']=len(chosen)
            self.pending=state
        score=baseline['score'].copy();pred=baseline['attack'].copy();used=False
        if self.active is not None and not source_supported:
            channels=self.guard._channels(self.active,x,mu,rec)
            score=(channels/self.active['divisors']).max(1)
            # Preserve exactly the R5 support/envelope constraints, including
            # the allowed small PING control mass exception.
            violations=np.abs(raw[:,b['constant_indices']]-b['constant_values'])>1e-6
            ping=(raw[:,42]==1)&(raw[:,34]==1)&(raw[:,35]==0)&(raw[:,55]==0)&(raw[:,37]==1)&(raw[:,36]==0)&(raw[:,12]==2)
            for k,j in enumerate(b['constant_indices']):
                if j==42 and float(ping.mean())<=g['max_new_control_mass']:violations[ping,k]=False
            envelope=(raw[:,0]<=g['frame_cap'])&(raw[:,12]<=g['payload_cap'])&(raw[:,36]<=g['mqtt_length_cap'])&(raw[:,13]<=65535)
            hard=violations.any(1)|~envelope
            score[hard]=np.maximum(score[hard],b['threshold']+1.);pred=score>b['threshold'];used=True
            cut=self.active['divisors']*b['threshold']
        else:cut=np.asarray(baseline['effective_log_channel_thresholds'])
        cut_changed=not np.allclose(cut,self.last_cut,rtol=1e-6,atol=1e-8);self.last_cut=cut.copy()
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.window]));audit=rng.choice(n,min(25,n),False)
        rest=np.setdiff1d(np.arange(n),audit);selected=np.r_[audit,rest[np.argsort(np.abs(score[rest]-b['threshold']))[:25]]]
        for j in selected:self.buffer.append(dict(packet_index=int(ids[j]),window=self.window,role='audit' if j in audit else 'uncertainty',
            source_attack=bool(r['source_attack'][j]),model_attack=bool(pred[j]),score=float(score[j]),scalar_threshold=b['threshold'],
            reference_generation=self.generation,verdict='model_only_not_confirmed'))
        r.update(attack=pred,score=score,selected=len(selected),buffer_occupancy=len(self.buffer),reference_generation=self.generation,
            reference_refreshed=promoted,adapted=used or baseline['adapted'],effective_log_channel_thresholds=cut.tolist(),
            effective_raw_channel_thresholds=np.expm1(np.minimum(cut,700)).tolist(),effective_thresholds_changed=bool(cut_changed),
            decision_reason='temporal_reference' if used else 'r5_fallback_'+baseline['decision_reason'],
            policy='temporal_balanced' if self.balanced else 'temporal',temporal_validation=validation,
            fit_window=self.active['fit_window'] if used else None,calibration_window=self.active['calibration_window'] if used else None,
            output_window=self.window,independent_core_sessions=int(len(np.unique(self.context[0][chosen]))) if len(chosen) else 0,
            pending_reference=self.pending is not None,ready_reference=self.ready is not None,
            note='Temporal candidate fit/calibration/output use different windows; pseudo-benign can still contain attacks. R5 fallback may fit current window.')
        self.context=None
        return r
