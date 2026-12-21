"""Bounded early session alarms; never fit a reference or change packet labels.

Only validated client PUBLISH byte owners in the pending buffer can support a
behavioral alarm. The session must have its own repeated-unclean-close risk,
and BOTH frozen-reference model views must alert. These are suspicions, not
confirmed malicious sessions. Callers drain the separate event queue.
"""
from runtime.paths import RUNTIME_DIR
from collections import OrderedDict,deque
import time
import json
from pathlib import Path
import numpy as np
from runtime.core.features import window_features


class EarlySessionAlerts:
    def __init__(self,probe_interval=1.,probe_policy='interval'):
        if probe_policy not in ('interval','event'):raise ValueError('Unknown early probe policy')
        if not np.isfinite(probe_interval) or probe_interval<=0:raise ValueError('Probe interval must be positive and finite')
        self.probe_policy=probe_policy;self.event_probed=OrderedDict()
        self.event_profile=json.loads((RUNTIME_DIR/'event_review_profile.json').read_text())
        self.minimum_event_support=int(self.event_profile['minimum_distinct_sessions'])
        self.probe_interval=float(probe_interval);self.last_probe=-float('inf')
        self.last_behavior_serial=0;self.alerted=OrderedDict();self.queue=deque(maxlen=4096)
        self.stats=dict(probes=0,events=0,max_probe_rows=0,dropped_events=0,processing_seconds=0.)

    def observe(self,stream,now):
        inspector=stream.inspector
        serial=inspector.behavior_counts.get('session_risk_events',0)
        if self.probe_policy=='interval':
            if serial<=self.last_behavior_serial or now-self.last_probe<self.probe_interval:return
        elif serial<=self.last_behavior_serial:
            # A newly closed session can acquire its own risk while its actor
            # is already risky, without creating another fast-close event.
            # Inspect only that new session until a new actor event asks us to
            # revisit other pending owners. ACKs never become model evidence.
            latest=inspector.records.get(stream.pending[-1][3],{}) if stream.pending else {}
            sid=latest.get('session_id')
            if (not sid or sid in self.event_probed or not inspector.risk(sid,now)
                or not inspector.own_unclean(sid)):return
        if not stream.pending:
            self.last_behavior_serial=serial;return
        engine=stream.engine
        if not all(hasattr(getattr(engine,n,None),'score_state') for n in ['base','guard']):return
        started=time.perf_counter();self.last_probe=now;self.last_behavior_serial=serial
        eligible={};group_support={}
        for i,p in enumerate(stream.pending):
            pid=p[3];obs=inspector.records.get(pid,{})
            sid=obs.get('session_id');row=inspector.behavior_sessions.get(sid,{})
            group=row.get('group')
            if group not in group_support:
                history=inspector.recent.get(group,())
                group_support[group]=len({key for stamp,key in history if now-stamp<=self.event_profile['horizon_seconds']})
            support=group_support[group]
            if self.probe_policy=='event' and support<self.minimum_event_support:continue
            if (sid and sid not in self.alerted and (self.probe_policy!='event' or sid not in self.event_probed)
                and inspector.risk(sid,now) and inspector.own_unclean(sid)
                and obs.get('status')=='mqtt_valid' and not obs.get('error') and obs.get('payload_bytes',0)>0
                and pid in row.get('owners',())):
                eligible.setdefault(sid,[]).append(i)
        if not eligible:return
        if self.probe_policy=='event':
            # One model probe per newly eligible session, even if its score is
            # negative. This bounds repeated work and is checkpointed with the
            # alert state. It does not turn risk into a positive model score.
            for sid in eligible:self.event_probed[sid]=True
            while len(self.event_probed)>4096:self.event_probed.popitem(last=False)
        batch=stream.pending;indices=sorted({i for group in eligible.values() for i in group})
        physical=window_features([p[0] for p in batch],[p[1] for p in batch],[p[2] for p in batch])
        alternate,_=inspector.feature_view(batch)
        # Only read references installed by previous packet-window flushes.
        # The probe does not call engine.predict, advance its IDs/RNG, or fit.
        base_state=engine.base.active;guard_state=engine.guard.active
        base_scores,_=engine.base.score_state(base_state,physical[indices])
        guard_scores,_=engine.guard.score_state(guard_state,alternate[indices])
        # An adapted reference alone must not create a high-confidence early
        # alarm for a PUBLISH that both original frozen-source views accept.
        # Final packet classifier is unchanged and can still flag such rows.
        source_base=base_scores if base_state is None else engine.source.predict(physical[indices])['score']
        source_guard=guard_scores if guard_state is None else engine.source.predict(alternate[indices])['score']
        threshold=float(engine.source.bundle['threshold'])
        lookup={i:j for j,i in enumerate(indices)}
        for sid,group in eligible.items():
            positive=[i for i in group if base_scores[lookup[i]]>threshold and guard_scores[lookup[i]]>threshold and source_base[lookup[i]]>threshold and source_guard[lookup[i]]>threshold]
            if not positive:continue
            i=max(positive,key=lambda i:min(base_scores[lookup[i]],guard_scores[lookup[i]]));j=lookup[i]
            packet=batch[i]
            event=dict(event_id=self.stats['events']+1,unit='session_early_model_alert',session_id=sid,
                emitted_at=float(now),evidence_packet_ids=[int(packet[3])],
                input_file_index=packet[5].get('file_index'),packet_index_in_file=packet[5].get('local_packet_index'),
                source='calibrated_own_risk_source_and_two_reference_views',minimum_distinct_support=self.minimum_event_support,frozen_physical_score=float(source_base[j]),frozen_protected_score=float(source_guard[j]),physical_score=float(base_scores[j]),protected_score=float(guard_scores[j]),
                scalar_threshold=threshold,physical_reference_generation=engine.base.generation if base_state is not None else 0,
                protected_reference_generation=engine.guard.generation if guard_state is not None else 0,reference_fit='previous_completed_window_or_frozen_source',
                scoring_scope='partial_pending_buffer_no_fit',confirmed_attack=False,changes_packet_labels=False)
            if len(self.queue)==self.queue.maxlen:self.stats['dropped_events']+=1
            self.queue.append(event);self.stats['events']+=1;self.alerted[sid]=True
            while len(self.alerted)>4096:self.alerted.popitem(last=False)
        self.stats['probes']+=1;self.stats['max_probe_rows']=max(self.stats['max_probe_rows'],len(batch))
        self.stats['processing_seconds']+=time.perf_counter()-started

    def drain(self):
        events=list(self.queue);self.queue.clear();return events

    def finish_input(self):
        self.alerted.clear();self.event_probed.clear();self.last_probe=-float('inf');self.last_behavior_serial=0
