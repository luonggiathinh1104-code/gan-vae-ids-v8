"""R5 packet inference plus session evidence; no connection-label propagation."""
import numpy as np
from runtime.io.stream import PacketBuffer
from runtime.core.features import record,window_features
from runtime.protocol.reassembled_view import ReassembledInspector


class SessionBuffer(PacketBuffer):
    def __init__(self,engine=None,max_packets=1000,max_wait_seconds=30.,session_mode='guard',early_session_alerts=False,early_probe_policy='interval',adaptive_flush_seconds=None,adaptive_behavior=False,at_v2=False,warmup_max_packets=256,warmup_max_wait_seconds=10.0,pure_ai=True,strict_pure_ai=False):
        if engine is None:
            from runtime.controller import build_engine
            engine=build_engine(session_mode=session_mode)
        super().__init__(engine,max_packets=max_packets,max_wait_seconds=max_wait_seconds)
        self.adaptive_flush_seconds=None if adaptive_flush_seconds is None else float(adaptive_flush_seconds)
        self.adaptive_behavior=bool(adaptive_behavior)
        self.at_v2=bool(at_v2)
        self.strict_pure_ai=bool(strict_pure_ai)
        self.pure_ai=bool(pure_ai) or self.strict_pure_ai
        self.warmup_max_packets=int(warmup_max_packets)
        self.warmup_max_wait_seconds=float(warmup_max_wait_seconds)
        from runtime.protocol.mqtt_behavior import ContextInspector,BehaviorScorer
        self.inspector=ContextInspector();self.inspector.adaptive_behavior=self.adaptive_behavior
        self.behavior_scorer=BehaviorScorer();self.session_mode=session_mode
        self.event_serial=0
        from runtime.protocol.benign_protocol import ProtocolProfiles
        self.protocol_profiles=ProtocolProfiles()
        from runtime.protocol.session_quality import SessionQuality
        self.session_quality=SessionQuality()
        from runtime.drift.target_reference import TargetReference
        self.target_reference=TargetReference()
        self.target_reference.adaptive_behavior=self.adaptive_behavior
        self.target_reference.at_v2=self.at_v2
        if hasattr(self,'engine') and self.engine is not None:
            self.engine.adaptive_behavior=self.adaptive_behavior
            self.engine.pure_ai=self.pure_ai
            self.engine.strict_pure_ai=self.strict_pure_ai
            if hasattr(self.engine,'source') and self.engine.source is not None:
                self.engine.source.pure_ai=self.pure_ai
                self.engine.source.strict_pure_ai=self.strict_pure_ai
            fb=getattr(self.engine,'fallback',None)
            if fb is not None and hasattr(fb,'source') and fb.source is not None:
                fb.source.pure_ai=self.pure_ai
                fb.source.strict_pure_ai=self.strict_pure_ai
        from runtime.drift.media_target import MediaTarget
        self.media_target=MediaTarget()
        from runtime.core.model import count_decoder_rows
        decoder=self.engine.source.vae.decoder
        decoder.measured_forward_rows=0
        decoder.register_forward_pre_hook(count_decoder_rows)
        from runtime.protocol.early_alerts import EarlySessionAlerts
        if early_probe_policy not in ('interval','event'):raise ValueError('Unknown early probe policy')
        if early_probe_policy!='interval' and not early_session_alerts:raise ValueError('Event probing requires early alerts')
        self.early_alerts=EarlySessionAlerts(probe_policy=early_probe_policy) if early_session_alerts else None

    def _in_at_v2_warmup(self):
        # Never switch window duration mid-stream (window_features depends on window span);
        # callers needing fast cold-start on low-rate streams pass uniform --max-packets / --max-buffer-seconds.
        return False

    @property
    def deadline(self):
        if not self.pending:
            return None
        wait=min(self.max_wait_seconds,self.warmup_max_wait_seconds) if self._in_at_v2_warmup() else self.max_wait_seconds
        return self.pending[0][4]+wait

    def push_packet(self,packet,link,packet_id,clock,metadata=None):
        events=[]
        # Fire a due timer BEFORE inspecting the next packet: no look-ahead.
        if self.deadline is not None and clock>=self.deadline:
            event=self.poll(self.deadline)
            if event:events.append(event)
        self.session_quality.observe(packet,link,packet_id,clock)
        self.protocol_profiles.observe(packet,link,packet_id,clock)
        self.media_target.observe(packet,link,packet_id,clock)
        obs=self.inspector.observe(packet,link,packet_id,clock)
        raw,flow,direction=record(packet,link)
        events.extend(super().push(raw,flow,direction,packet_id,clock,metadata))
        if self._in_at_v2_warmup() and len(self.pending)>=min(self.max_packets,self.warmup_max_packets):
            ev=self._flush(clock,'warmup_capacity')
            if ev:events.append(ev)
        if self.early_alerts is not None:self.early_alerts.observe(self,clock)
        if (
            self.adaptive_flush_seconds is not None
            and self.pending
            and (clock-self.pending[0][4])>=self.adaptive_flush_seconds
        ):
            sid=obs.get('session_id')
            if bool(obs.get('error',False)) or self.inspector.risk(sid,clock):
                ev=self._flush(clock,'adaptive_risk')
                if ev:events.append(ev)
        return events

    def drain_alerts(self):
        return self.early_alerts.drain() if self.early_alerts is not None else []

    def _flush(self,now,reason):
        if not self.pending:return None
        decoder_before=self.engine.source.vae.decoder.measured_forward_rows
        batch=self.pending;ids=[p[3] for p in batch]
        strict_pure_ai=bool(getattr(self,'strict_pure_ai',False))
        pure_ai=bool(getattr(self,'pure_ai',True)) or strict_pure_ai
        if pure_ai:
            behavior_scores=np.zeros(len(ids),dtype=np.float64)
            behavior_bad=np.zeros(len(ids),dtype=bool)
            behavior_exempt=0
            burst_alerts=0
        else:
            behavior_scores=self.behavior_scorer.score_pending(self.inspector,ids)
            behavior_bad=behavior_scores>1.
            behavior_exempt=0
            burst_alerts=0
        if (not pure_ai) and getattr(self,'adaptive_behavior',False):
            for j,pid in enumerate(ids):
                obs=self.inspector.records.get(pid,{})
                sid=obs.get('session_id')
                if sid:
                    burst_anom,_=self.inspector.burst_session_anomaly(sid,now)
                    if burst_anom:
                        behavior_bad[j]=True
                        burst_alerts+=1
                        continue
                if not behavior_bad[j]:
                    continue
                if obs.get('error',False) or obs.get('status') not in ('mqtt_valid','tcp_control_no_payload'):
                    continue
                if not sid or self.inspector.risk(sid,now):
                    continue
                b=self.inspector.behavior_sessions.get(sid,{})
                has_handshake=bool(b.get('connect',False) and b.get('accepted',False))
                first_ts=b['first'] if b.get('first') is not None else now
                last_ts=b['last'] if b.get('last') is not None else first_ts
                active_elapsed=max(0.0,last_ts-first_ts)
                midstream_clean=bool(b.get('publish',False) and b.get('message_count',0)>=10 and b.get('client_messages',0)>=3 and b.get('server_messages',0)>=3)
                midstream_qos0_clean=bool(
                    not b.get('connect',False) and not b.get('syn_seen',False) and not b.get('closed',False)
                    and b.get('publish',False) and b.get('message_count',0)>=3 and b.get('client_messages',0)>=3
                    and active_elapsed>=2.0 and (b.get('message_count',0)/max(1.0,active_elapsed))<=20.0
                )
                midstream_any=midstream_clean or midstream_qos0_clean
                if b.get('version') not in (3,4) and not (midstream_any and b.get('version') in (None,3,4)):
                    continue
                if not (has_handshake or midstream_any):
                    continue
                if b.get('closed',False) and not b.get('disconnect',False):
                    continue
                if b.get('message_count',0)/max(1.0,now-b.get('first',now))>20.0:
                    continue
                if self.inspector.semantic.get(sid,{}).get('wildcard_filters',0)!=0:
                    continue
                clean_pub=b.get('publish',False) and b.get('message_count',0)>=3 and b.get('client_messages',0)>=2 and b.get('server_messages',0)>=1
                clean_disc=b.get('disconnect',False) and b.get('message_count',0)>=2
                clean_live=(not b.get('closed',False)) and b.get('client_messages',0)>=1 and b.get('server_messages',0)>=1
                if clean_pub or clean_disc or clean_live or midstream_any:
                    behavior_bad[j]=False
                    behavior_exempt+=1
        observations=[self.inspector.records.get(pid,{}) for pid in ids]
        allowed=[self.inspector.core_allowed(pid,now) and not behavior_bad[j] for j,pid in enumerate(ids)]
        physical=window_features([p[0] for p in batch],[p[1] for p in batch],[p[2] for p in batch])
        x,view_changed=self.inspector.feature_view(batch,physical=physical)
        if self.session_mode=='observe':x=physical;view_changed[:]=False
        if hasattr(self.engine,'set_feature_views'):self.engine.set_feature_views(physical)
        if hasattr(self.engine,'set_window_context'):
            if hasattr(self.engine,'set_admission_context'):
                self.engine.set_admission_context([self.inspector.legacy_cohort(o.get('session_id'),now) for o in observations],
                    [bool(o.get('session_id') and o['session_id'].startswith('transport:')) for o in observations])
            if hasattr(self.engine,'set_session_evidence'):
                if getattr(self,'adaptive_behavior',False):
                    ev_flags=[]
                    for o in observations:
                        sid=o.get('session_id')
                        if sid is None:
                            ev_flags.append(False)
                        elif sid.startswith('transport:'):
                            ev_flags.append(self.inspector.stable_cohort(sid,now))
                        else:
                            b=self.inspector.behavior_sessions.get(sid,{})
                            has_hs=bool(b.get('connect',False) and b.get('accepted',False) and (b.get('publish',False) or b.get('message_count',0)>=3))
                            mid_ok=bool(b.get('publish',False) and b.get('message_count',0)>=10 and b.get('client_messages',0)>=3 and b.get('server_messages',0)>=3)
                            first_ts=b['first'] if b.get('first') is not None else now
                            last_ts=b['last'] if b.get('last') is not None else first_ts
                            active_elapsed=max(0.0,last_ts-first_ts)
                            mid_qos0_ok=bool(
                                not b.get('connect',False) and not b.get('syn_seen',False) and not b.get('closed',False)
                                and b.get('publish',False) and b.get('message_count',0)>=3 and b.get('client_messages',0)>=3
                                and active_elapsed>=2.0 and (b.get('message_count',0)/max(1.0,active_elapsed))<=20.0
                                and self.inspector.semantic.get(sid,{}).get('wildcard_filters',0)==0
                            )
                            clean_state=not (b.get('closed',False) and not b.get('disconnect',False))
                            burst_anom=(False if pure_ai else self.inspector.burst_session_anomaly(sid,now)[0])
                            ev_flags.append((has_hs or mid_ok or mid_qos0_ok) and clean_state and not burst_anom)
                    self.engine.set_session_evidence(ev_flags)
                else:
                    self.engine.set_session_evidence([o.get('session_id') is not None and (not o['session_id'].startswith('transport:') or self.inspector.stable_cohort(o['session_id'],now)) for o in observations])
            sids=[o.get('session_id') or 'other:'+batch[j][1].hex() for j,o in enumerate(observations)]
            ages=[now-self.inspector.behavior_sessions.get(o.get('session_id'),{}).get('first',now) for o in observations]
            own=[self.inspector.risk(o.get('session_id'),now) and self.inspector.own_unclean(o.get('session_id')) for o in observations]
            cohort=[self.inspector.stable_cohort(o.get('session_id'),now) for o in observations]
            if getattr(self.engine,'governor',None):
                groups=[self.inspector.behavior_sessions.get(o.get('session_id'),{}).get('group') or sids[j] for j,o in enumerate(observations)]
                self.engine.set_window_context(sids,ages,now,own,cohort,groups)
            else:self.engine.set_window_context(sids,ages,now,own,cohort)
        if hasattr(self.engine,'set_control_publishers'):
            self.engine.set_control_publishers([bool(o.get('status')=='mqtt_valid' and
                o.get('payload_bytes',0)>0 and pid in
                self.inspector.behavior_sessions.get(o.get('session_id'),{}).get('owners',())) for o,pid in zip(observations,ids)])
        if hasattr(self.engine,'set_protocol_context'):self.engine.set_protocol_context([self.inspector.protocol_candidate(pid,now) for pid in ids])
        if hasattr(self.engine,'set_diversity_context'):
            # Keep every clear MQTT row in R743: removing normal rows from
            # its reference updates changes subsequent risk/control scores.
            # UDP overload is vetoed at observation AND flush time.
            permit=[];subtypes=[]
            for j,pid in enumerate(ids):
                o=observations[j]
                udp=physical[j,7]>0
                rate=(not udp) or (o.get('diversity_rate_ok',False) and self.inspector.media_envelope.permits(now))
                if udp and o.get('diversity_type')==92:rate=o.get('quic_rate_ok',False) and self.inspector.quic_envelope.permits(now)
                sid=o.get('session_id') or ''
                state=self.inspector.transport_states.get(sid.split(':')[1],{}) if sid.startswith('transport:') else {}
                # Learned header similarity alone cannot clear arbitrary TCP,
                # mDNS/DNS, or an unknown UDP flow. Restrict new coverage.
                app=state.get('application_context')
                bulk=state.get('bulk_payloads',[0,0]);small=state.get('small_payloads',[0,0]);side=int(bulk[1]>bulk[0])
                bulk_http=bulk[side]>=128 and bulk[side]/max(1,state.get('payloads',[0,0])[side])>=.9 and small[1-side]<=5
                # Framing alone on a short encrypted exchange does not
                # justify overriding the source model with a new reference.
                tls=physical[j,6]>0 and app is not None and app.tls_application
                tcp_service=physical[j,6]>0 and app is not None and ((physical[j,24]>0 and (app.http_download or bulk_http)) or tls) and not state.get('http_error',False)
                stream=state.get('rtp_streams',{}).get(o.get('rtp_stream_key'))
                # Offline-trained diversity reference is frozen: unlike the
                # R743 online bootstrap, it cannot fit an incoming RTP impostor.
                # Still require a sustained RTP sequence, time and rate guard.
                stable=lambda v:v is not None and v['n']>=128 and v['good']/max(1,v['n']-1)>=.99 and now-v['first']>=1.
                # Captures may contain only one direction. A parsed long
                # header plus repeated flow observations is context, not
                # authenticated QUIC; frozen-reference and rate guards apply.
                quic_context=len(state.get('quic_headers',()))>=1 and state.get('n',0)>=3
                dtls_context=o.get('diversity_type')==102 and len(state.get('dtls_records',()))>=2 and state.get('n',0)>=3
                media=udp and (o.get('diversity_protocol_ok',False) or dtls_context or (o.get('diversity_type')==92 and quic_context) or stable(stream) or (o.get('media_aux_ok',False) and any(stable(v) for v in state.get('rtp_streams',{}).values())))
                row=self.inspector.behavior_sessions.get(sid,{})
                age=now-row.get('first',now)
                sustained=(not row.get('closed',True) or row.get('disconnect',False)) and row.get('publish',False) and age>=1. and row.get('message_count',0)>=3 and row.get('message_count',0)/max(age,1.)<=20 and row.get('client_messages',0)>=1 and row.get('server_messages',0)>=1 and (row.get('accepted',False) or (row.get('ping_requests',0)>=1 and row.get('ping_responses',0)>=1))
                mqtt=(not pure_ai) and physical[j,26]>0 and (bool(cohort[j]) or sustained) and self.inspector.core_allowed(pid,now)
                # MQTT gets a late model recheck, never bypassing R743 updates.
                link_context=o.get('link_context_ok',False)
                permit.append(not behavior_bad[j] and not o.get('error') and rate and not own[j] and ((o.get('status') in ('not_plain_mqtt','opaque_tls') and (tcp_service or media or link_context)) or mqtt))
                subtypes.append(o.get('link_type',0) or (98 if tls else o.get('diversity_type',0)))
            self.engine.set_diversity_context(permit,subtypes)
        allowed_arr=np.asarray(allowed,bool)
        early_exit_on=bool(getattr(self.engine,'early_exit',False))
        pre_error=np.asarray([bool(o.get('error',False)) for o in observations])
        risk_mask=np.asarray([bool(self.inspector.risk(o.get('session_id'),now)) for o in observations])
        if strict_pure_ai:
            sq_raw=np.zeros(len(ids),bool)
            ss=np.full(len(ids),np.inf)
        else:
            sq_raw,ss=self.session_quality.predict(ids)
        pre_mask=sq_raw&allowed_arr&~pre_error&~behavior_bad&early_exit_on&~risk_mask
        self.engine.predecoder_quality=(pre_mask.copy(),ss)
        if hasattr(self.engine,'set_eefp_guards'):
            media_elig=np.asarray([bool(self.media_target.records.get(pid) and self.media_target.eligible(self.media_target.records[pid],now,self.inspector.media_envelope)) for pid in ids],bool)
            if pure_ai:
                self.engine.set_eefp_guards(np.zeros(len(ids),bool),np.zeros(len(ids),bool),media_elig)
            else:
                self.engine.set_eefp_guards(behavior_bad,pre_error,media_elig)
        if hasattr(self.engine,'set_online_refs'):
            adapt_on=bool(getattr(getattr(self.engine,'fallback',self.engine),'adaptation',True))
            hard_pre=pre_error|behavior_bad
            mqtt_refs=self.target_reference.eligible_active_refs(x,ids,self.inspector,now,hard_pre,enabled=adapt_on)
            media_refs=self.media_target.eligible_active_refs(ids,now,self.inspector.media_envelope,hard_pre,enabled=adapt_on)
            self.engine.set_online_refs(mqtt_refs+media_refs)
        result=self.engine.predict(x,ids,core_allowed=allowed if self.session_mode=='guard' else None)
        error=pre_error
        skip_ex1_norm=result.get('eefp_exit1_normal_mask')
        adapt_flag=bool(getattr(getattr(self.engine,'fallback',self.engine),'adaptation',True))
        target_used,target_score,target_generation,target_diag=self.target_reference.step(self.engine.source,x,ids,self.inspector,now,error|behavior_bad,result['source_attack'],enabled=adapt_flag,skip_scoring_mask=skip_ex1_norm)
        result['score'][target_used]=target_score[target_used]*result['scalar_threshold']
        result['attack'][target_used]=target_score[target_used]>1.
        result['reference_refreshed'] |= bool(target_diag['deployments_for_next_window'])
        result['effective_thresholds_changed'] |= bool(target_diag['deployments_for_next_window'])
        result.update(target_reference=target_diag,target_reference_used_packets=int(target_used.sum()))
        media_used,media_score,media_generation,media_diag=self.media_target.step(self.engine.source,x,ids,now,self.inspector.media_envelope,error|behavior_bad,adapt_flag,skip_scoring_mask=skip_ex1_norm)
        result['score'][media_used]=media_score[media_used]*result['scalar_threshold']
        result['attack'][media_used]=media_score[media_used]>1.
        result['reference_refreshed'] |= bool(media_diag['deploy_for_next_window'])
        result['effective_thresholds_changed'] |= bool(media_diag['deploy_for_next_window'])
        result['media_target_reference']=media_diag
        if strict_pure_ai:
            pp=np.zeros(len(ids),bool)
            ps=np.full(len(ids),np.inf)
            pf=['']*len(ids)
        else:
            pp,ps,pf=self.protocol_profiles.predict(ids,now)
        pp &= allowed_arr&~error&~behavior_bad&early_exit_on
        removed=pp&result['attack']
        result['attack'][pp]=False
        result['score'][pp]=np.minimum(result['score'][pp],ps[pp]*result['scalar_threshold'])
        result.update(benign_protocol_accepted=int(pp.sum()),benign_protocol_fp_candidate_removed=int(removed.sum()),benign_protocol_stats=dict(self.protocol_profiles.observer.stats),benign_protocol_is_early_exit=False)
        sq=pre_mask
        sq_removed=sq&result['attack']
        result['attack'][sq]=False
        result['score'][sq]=np.minimum(result['score'][sq],ss[sq]*result['scalar_threshold'])
        result.update(session_quality_accepted=int(sq.sum()),session_quality_removed=int(sq_removed.sum()),session_quality_is_early_exit=False)
        if self.session_mode=='guard' and not pure_ai:
            result['attack'] |= error | behavior_bad
            result['score'][behavior_bad]=np.maximum(result['score'][behavior_bad],result['scalar_threshold']*behavior_scores[behavior_bad])
            result['score'][error]=np.maximum(result['score'][error],result['scalar_threshold']+1.)
        if getattr(self.engine,'collect_eefp_records',False) and getattr(self.engine,'collected_windows',None):
            self.engine.collected_windows[-1]['y3']=np.asarray(result['attack'],dtype=np.uint8)
        result.update(pure_ai=pure_ai,strict_pure_ai=strict_pure_ai,mqtt_behavior_alerts=int(behavior_bad.sum()),mqtt_behavior_method='disabled_pure_ai' if pure_ai else 'benign_context_nearest_at_buffer_flush',mqtt_behavior_confirmed_attack=False)
        if getattr(self,'adaptive_behavior',False):
            result.update(mqtt_behavior_adaptive_exempt=int(behavior_exempt),mqtt_behavior_burst_alerts=int(burst_alerts))
        records=[]
        routed=getattr(self.engine,'last_routed_mask',np.zeros(len(ids),bool))
        kinds=getattr(self.engine,'last_scorer_kind',np.asarray(['r5_reference']*len(ids)))
        generations=getattr(self.engine,'last_scorer_generation',np.full(len(ids),result.get('reference_generation',0)))
        kinds=np.asarray(kinds,dtype='<U40').copy();kinds[behavior_bad]='mqtt_behavior_context'
        kinds[target_used]='mqtt_protocol_target_reference'
        kinds[media_used]='mpegts_flow_target_reference'
        generations=np.asarray(generations).copy();generations[target_used]=target_generation[target_used]
        generations[media_used]=media_generation[media_used]
        for j in np.flatnonzero(pp):kinds[j]='benign_'+pf[j].lower()+'_profile'
        for j in np.flatnonzero(sq_removed):kinds[j]='session_quality_packet_control'
        # Keep uncertainty selection and recorded buffer scores consistent with
        # the final calibrated decision; entries are still model-only verdicts.
        from collections import deque
        keep=[row for row in self.engine.buffer if row['window']!=self.engine.window]
        rng=np.random.default_rng(np.random.SeedSequence([self.engine.seed,self.engine.window]));audit=rng.choice(len(ids),min(25,len(ids)),False)
        rest=np.setdiff1d(np.arange(len(ids)),audit);selected=np.r_[audit,rest[np.argsort(np.abs(result['score'][rest]-result['scalar_threshold']))[:25]]]
        for j in selected:
            keep.append(dict(packet_index=int(ids[j]),window=self.engine.window,role='audit' if j in audit else 'uncertainty',model_attack=bool(result['attack'][j]),source_attack=None if result['source_attack'][j]<0 else bool(result['source_attack'][j]),score=float(result['score'][j]),scalar_threshold=result['scalar_threshold'],scorer=str(kinds[j]),reference_generation=int(generations[j]),verdict='model_only_not_confirmed'))
        self.engine.buffer=deque(keep,maxlen=1000);result.update(selected=len(selected),buffer_occupancy=len(self.engine.buffer))
        for j,pid in enumerate(ids):
            obs=self.inspector.records.get(pid,{})
            records.append(dict(session_id=obs.get('session_id'),status=obs.get('status','expired_record'),
                protocol_error=bool(obs.get('error',False)),session_risk=self.inspector.risk(obs.get('session_id'),now),
                core_allowed=allowed[j],payload_bytes=obs.get('payload_bytes',0),
                stable_cohort=self.inspector.stable_cohort(obs.get('session_id'),now),
                own_session_risk=self.inspector.risk(obs.get('session_id'),now) and self.inspector.own_unclean(obs.get('session_id')),
                scorer=str(kinds[j]),scorer_reference_generation=int(generations[j]),reassembled_feature=bool(view_changed[j])))
        new_behavior=[e for e in self.inspector.behavior_events if e['event_id']>self.event_serial]
        if new_behavior:self.event_serial=max(e['event_id'] for e in new_behavior)
        adapt_enabled=bool(getattr(getattr(self.engine,'fallback',self.engine),'adaptation',True))
        target_ref_active=any(g['active'] is not None for g in self.target_reference.groups.values())
        media_ref_active=any(g['active'] is not None for g in self.media_target.refs.values())
        fb=getattr(self.engine,'fallback',None)
        lifecycle_active=(fb is not None and hasattr(fb,'original') and hasattr(fb,'extended') and any(ref.active is not None for ref in (fb.original.base,fb.original.guard,fb.extended.base,fb.extended.guard)))
        any_ref_active=target_ref_active or media_ref_active or lifecycle_active
        collecting_ref=(
            (target_diag['collected_rows']>0)
            or (media_diag['eligible']>0 and media_diag['used']==0)
            or (result.get('reference_lifecycle',{}).get('pending_fit_window') is not None)
        )
        if not adapt_enabled:
            adaptation_state='disabled'
        elif any_ref_active:
            adaptation_state='adapted'
        elif collecting_ref:
            adaptation_state='warming_up'
        else:
            adaptation_state='source_nominal'
        result.update(
            adaptation_state=adaptation_state,
            warming_up=(adaptation_state=='warming_up'),
            warmup_alerts=(int(result['attack'].sum()) if adaptation_state=='warming_up' else 0),
        )
        result.update(flush_reason=reason,emitted_at=float(now),buffered_packets=len(batch),
            max_buffer_wait_seconds=max(float(now-p[4]) for p in batch),
            timeout_bound_exceeded=now-batch[0][4]>self.max_wait_seconds+1e-8,
            session_mode=self.session_mode,session_behavior_events=new_behavior,reassembled_feature_packets=int(view_changed.sum()),
            stream_invalid_aggregate_corrected_packets=self.inspector.last_invalid_aggregate_corrections if self.session_mode=='guard' else 0,
            protocol_error_packets=int(error.sum()),session_risk_packets=sum(r['session_risk'] for r in records),
            protocol_core_excluded=sum(not r['core_allowed'] for r in records),
            packet_label_policy='Physical/reassembled model scores and offending bytes of definite MQTT violations. Session risk never relabels ACK/CONNACK.',
            session_records=records)
        result.update(media_rate_block_events=self.inspector.media_envelope.events,media_rate_blocked=not self.inspector.media_envelope.permits(now))
        result['decoder_forward_rows_flush']=self.engine.source.vae.decoder.measured_forward_rows-decoder_before
        self.pending=[]
        return dict(result=result,packets=[dict(packet_index=p[3],clock=p[4],metadata=p[5]) for p in batch])

    def finish_input(self):
        event=self.finish('file_boundary')
        self.inspector.finish_input()
        self.protocol_profiles.finish_input()
        self.media_target.finish_input()
        self.session_quality.finish_input()
        if self.early_alerts is not None:self.early_alerts.finish_input()
        return event
