"""Bounded alternate feature view from observed, validated TCP byte ranges.

This changes features, not packet bytes or labels. MQTT validity never implies
benign. The same frozen GAN-VAE scores the reconstructed view. Missing bytes,
conflicting overlaps, errors and unsupported versions retain physical scoring.
"""
from collections import OrderedDict,deque
import numpy as np
from runtime.protocol.behavior import BehaviorInspector
from runtime.core.features import record,mqtt_structure,window_features,BASIC,FEATURES
from runtime.protocol.mqtt_session import tcp_record
import dpkt,hashlib


class ReassembledInspector(BehaviorInspector):
    def __init__(self):
        super().__init__()
        self.raw_records=OrderedDict();self.views=OrderedDict()
        self.ranges=OrderedDict();self.range_count=0;self.message_serial=0
        self.new_views=0
        self.last_invalid_aggregate_corrections=0
        self.transport_states=OrderedDict();self.transport_serial=0
        self.observation_serial=0;self.mqtt_corroboration_cache=None
        from runtime.protocol.media_context import SourceEnvelope
        self.media_envelope=SourceEnvelope()
        quic_profile=dict(self.media_envelope.profile);quic_profile['byte_cap']=quic_profile.get('quic_byte_cap',quic_profile['byte_cap'])
        self.quic_envelope=SourceEnvelope(quic_profile)
        from runtime.protocol.link_context import LinkContext
        self.link_context=LinkContext()

    @staticmethod
    def _build_view(available, frame, unit):
        template = available[0].copy()
        template[0] = max(float(r[0] - r[12]) for r in available) + len(frame)
        template[1] = max(float(r[1] - r[12]) for r in available) + len(frame)
        template[12] = len(frame)
        template[17] = max(float(r[17]) for r in available)
        template[len(BASIC):] = mqtt_structure(frame)
        return (template, unit)

    def _materialize_view(self, q, idx, view):
        if len(view) == 4 and view[0] == 'lazy':
            _, raw0, frame, unit = view
            mat = self._build_view((raw0,), frame, unit)
            start, end, _ = q[idx]
            q[idx] = (start, end, mat)
            return mat
        return view

    def on_message(self,s,d,direction,frame,pids,now):
        super().on_message(s,d,direction,frame,pids,now)
        raw_records=self.raw_records
        available=[raw_records[p] for p in pids if p in raw_records]
        if not available:return
        self.message_serial+=1
        unit=('message',self.message_serial)
        is_split = len(pids) > 1 and len(set(pids)) > 1
        if is_split:
            view=self._build_view(available, frame, unit)
        else:
            view=('lazy', available[0], frame, unit)
        start=d.consumed;end=start+len(frame)
        key=(s.ident,direction)
        ranges=self.ranges.setdefault(key,deque())
        ranges.append((start,end,view));self.range_count+=1
        self.ranges.move_to_end(key)
        while self.range_count>4000 and self.ranges:
            old=next(iter(self.ranges));q=self.ranges[old];q.popleft();self.range_count-=1
            if not q:del self.ranges[old]
        # A packet owning several complete messages is deliberately not
        # rewritten: combining distinct messages needs a separate contract.
        views=self.views;records=self.records
        for pid in pids:
            if pid in views or records.get(pid,{}).get('messages',0)>0:views[pid]=None
            elif is_split:views[pid]=view
        self._trim()

    def _trim(self):
        while len(self.raw_records)>4000:self.raw_records.popitem(last=False)
        while len(self.views)>4000:self.views.popitem(last=False)

    def observe(self,packet,link,pid,now):
        self.observation_serial+=1
        raw,flow,direction=record(packet,link)
        self.raw_records[pid]=raw
        obs=super().observe(packet,link,pid,now)
        observed_link=self.link_context.observe(packet,link,pid,now);obs.update(observed_link)
        if obs['session_id'] is None and not raw[2] and (raw[6] or raw[7]):
            self._transport(packet,link,pid,now,raw,flow,direction,obs)
        if obs['status']=='tcp_retransmission' and not obs['error']:
            info=tcp_record(packet,link)
            s=self.sessions.get(info['key']) if info else None
            if s:
                d=s.directions.get(info['direction'])
                if d and d.origin is not None:
                    offset=((info['seq']+int(bool(info['flags']&2)))-d.origin)&0xffffffff
                    end=offset+len(info['payload'])
                    # The base reassembler checked retained overlap bytes.
                    # Do not trust duplicates older than its byte history.
                    if offset>=d.history_start and end<=d.next_offset:
                        q=self.ranges.get((s.ident,info['direction']))
                        if q:
                            for idx in range(len(q)-1,-1,-1):
                                lo,hi,view=q[idx]
                                if lo<=offset and end<=hi:
                                    self.views[pid]=self._materialize_view(q,idx,view);break
        self._trim()
        return obs

    def _transport(self,packet,link,pid,now,raw,flow,direction,obs):
        from runtime.core.fast_packet import parse_packet_fast
        fp=parse_packet_fast(packet if type(packet) is bytes else bytes(packet),int(link))
        if fp.tcp_info is not None:
            tcp=True;payload=fp.tcp_info['payload'];t_seq=fp.tcp_info['seq'];t_flags=fp.tcp_info['flags']
            t_sport=fp.sport;t_dport=fp.dport;src_ip=fp.src_ip;dst_ip=fp.dst_ip
        elif fp.udp_payload is not None:
            tcp=False;payload=fp.udp_payload;t_seq=0;t_flags=0
            t_sport=fp.sport;t_dport=fp.dport;src_ip=fp.src_ip;dst_ip=fp.dst_ip
        else:
            try:
                ip=dpkt.sll.SLL(packet).data if link==113 else dpkt.ethernet.Ethernet(packet).data
                t=ip.data;payload=bytes(t.data);tcp=isinstance(t,dpkt.tcp.TCP)
                t_seq=int(t.seq) if tcp else 0;t_flags=int(t.flags) if tcp else 0
                t_sport=int(t.sport);t_dport=int(t.dport);src_ip=bytes(ip.src);dst_ip=bytes(ip.dst)
            except Exception:return
        key=bytes(flow).hex()
        previous=self.transport_states.get(key)
        restart=previous is None or now-previous['last']>120. or (tcp and t_flags&2 and not t_flags&16 and previous.get('isn')!=t_seq)
        if restart:
            self.transport_serial+=1
            previous=dict(sid='transport:'+key+':'+str(self.transport_serial),first=now,last=now,n=0,directions=[0,0],payloads=[0,0],
                tcp=tcp,isn=t_seq if tcp and t_flags&2 else None,closed=False,http_error=False,bucket=int(now//30),bucket_n=0,peak_bucket=0)
            self.transport_states[key]=previous
        r=previous;self.transport_states.move_to_end(key)
        from runtime.core.eviction import clock_trim
        clock_trim(self.transport_states, 4096, lambda k, st: k == key or not (st.get('closed') or st.get('n', 0) < 10))
        if r['bucket']!=int(now//30):r['bucket']=int(now//30);r['bucket_n']=0
        r['last']=now;r['n']+=1;r['directions'][direction]+=1;r['payloads'][direction]+=int(bool(payload));r['bucket_n']+=1;r['peak_bucket']=max(r['peak_bucket'],r['bucket_n'])
        if tcp:
            bulk=r.setdefault('bulk_payloads',[0,0]);small=r.setdefault('small_payloads',[0,0])
            if len(payload)>=1024:bulk[direction]+=1
            elif payload:small[direction]+=1
            from runtime.protocol.transport_application import TransportApplication
            app=r.setdefault('application_context',TransportApplication())
            app.observe(payload,direction,t_seq+int(bool(t_flags&2)))
        if tcp and payload.startswith(b'HTTP/'):
            try:r['http_error'] |= int(payload.split(b' ',2)[1])>=400
            except (ValueError,IndexError):pass
        if tcp and t_flags&5:r['closed']=True
        if not tcp:
            self.media_envelope.observe(now,len(packet))
            obs['diversity_rate_ok']=self.media_envelope.permits(now)
            from runtime.protocol.transport_application import recognized_udp
            obs['diversity_protocol_ok']=recognized_udp(payload,t_sport,t_dport)
            from runtime.protocol.transport_application import udp_kind,quic_long
            obs['diversity_type']=udp_kind(payload,t_sport,t_dport)
            if obs['diversity_type']==92:
                self.quic_envelope.observe(now,len(packet));obs['quic_rate_ok']=self.quic_envelope.permits(now)
            if obs['diversity_type'] in (96,97,99,100):obs['diversity_protocol_ok']=True
            if obs['diversity_type']==102:
                dtls=r.setdefault('dtls_records',set())
                if len(dtls)<4:dtls.add(bytes(payload[:11]))
            if 443 in (t_sport,t_dport) and quic_long(payload):
                quic=r.setdefault('quic_headers',set())
                if len(quic)<4:quic.add(bytes(payload[:48]))
            stun=len(payload)>=20 and payload[0]>>6==0 and payload[4:8]==b'\x21\x12\xa4\x42' and int.from_bytes(payload[2:4],'big')+20==len(payload)
            rtcp=len(payload)>=8 and payload[0]>>6==2 and 192<=payload[1]<=223 and (int.from_bytes(payload[2:4],'big')+1)*4<=len(payload)
            obs['media_aux_ok']=bool(stun or rtcp)
            from runtime.protocol.media_context import MediaContext
            context=r.setdefault('media_context',MediaContext())
            context.observe(payload,direction,now)
            obs['media_context_ok']=context.permits(payload,direction,now) and self.media_envelope.permits(now)
            from runtime.protocol.protocol_reference import rtp_header
            h=rtp_header(payload)
            if h:
                seq,stamp,ssrc,pt=h;streams=r.setdefault('rtp_streams',OrderedDict());stream_key=(direction,ssrc,pt)
                v=streams.setdefault(stream_key,dict(first=now,n=0,good=0,last=None,ssrc=ssrc,pt=pt,bad=0))
                streams.move_to_end(stream_key)
                while len(streams)>8:streams.popitem(last=False)
                obs['rtp_stream_key']=stream_key
                v['n']+=1
                if (ssrc,pt)!=(v['ssrc'],v['pt']):v['bad']+=1
                if v['last'] is not None:v['good']+=int((seq-v['last'])%65536==1)
                v['last']=seq
        obs['session_id']=r['sid']
        group=hashlib.blake2b(repr(sorted([src_ip,dst_ip])).encode(),digest_size=16).hexdigest()
        # Transport evidence is explicitly distinct from an observed MQTT
        # handshake; do not synthesize CONNECT/CONNACK or confirmed labels.
        self.behavior_sessions[r['sid']]=dict(first=r['first'],connect=False,publish=False,disconnect=False,closed=r['closed'],accepted=False,message_count=0,group=group,transport=True)
        self.behavior_sessions.move_to_end(r['sid'])
        self._trim_behavior_sessions()

    def transport_candidate(self,sid,now):
        if not sid or not sid.startswith('transport:'):return False
        key=sid.split(':')[1];r=self.transport_states.get(key)
        if not r or r['sid']!=sid or r['closed'] or r['http_error']:return False
        duration=now-r['first']
        if r['tcp']:return r['n']>=200 and duration>=self.profile['fast_close_seconds'] and min(r['directions'])>=10 and sum(r['payloads'])>=20
        return r['n']>=20 and duration>=120. and r['peak_bucket']<=200

    def protocol_candidate(self,pid,now):
        obs=self.records.get(pid,{})
        sid=obs.get('session_id') or ''
        if not sid.startswith('transport:'):return False
        r=self.transport_states.get(sid.split(':')[1]);v=r.get('rtp_streams',{}).get(obs.get('rtp_stream_key')) if r and r['sid']==sid else None
        if not self.media_envelope.permits(now) or not obs.get('media_context_ok') or not v or v['bad'] or v['n']<200 or now-v['first']<30 or v['good']/max(1,v['n']-1)<.99:return False
        # Independent MQTT pseudo-cohorts corroborate environment change;
        # this does not authenticate the RTP sender or prove benign traffic.
        return True

    def feature_view(self,batch,physical=None):
        raw=[];flows=[];directions=[];units=[];changed=[]
        verified_flows=set();violations={}
        for p in batch:
            view=self.views.get(p[3]);obs=self.records.get(p[3],{})
            safe=view is not None and not obs.get('error') and obs.get('status') in ('mqtt_valid','tcp_retransmission')
            flow=bytes(p[1])
            if safe or (obs.get('status')=='mqtt_valid' and obs.get('messages',0)>0 and not obs.get('error')):
                verified_flows.add(flow)
            if obs.get('error'):
                violations.setdefault(flow,set()).add(p[3])
            if safe:
                raw.append(view[0]);units.append((p[1],view[1]));changed.append(True)
            else:
                raw.append(p[0]);units.append((p[1],('physical',p[3])));changed.append(False)
            flows.append(p[1]);directions.append(p[2])
        if physical is not None and not any(changed):
            features=physical.copy()
        else:
            # Count a reconstructed message once in per-flow aggregates, then
            # broadcast its model feature to the byte-owning physical packets.
            unique={};take=[];inverse=[]
            for i,unit in enumerate(units):
                if unit not in unique:unique[unit]=len(take);take.append(i)
                inverse.append(unique[unit])
            features=window_features([raw[i] for i in take],[flows[i] for i in take],[directions[i] for i in take])
            features=features[np.asarray(inverse)]
        # Packet-local parsing can mistake a fragment or a coalesced tail for
        # an invalid header. Do not broadcast that guess to verified peers in
        # the alternate view. Count definite stream-violation byte owners in
        # this window instead; unknown flows retain the physical aggregate.
        # This does not clear a packet's own header flags or core exclusion:
        # missing bytes remain uncertainty, never evidence of benign traffic.
        column=FEATURES.index('flow.invalid_count')
        self.last_invalid_aggregate_corrections=0
        for i,flow in enumerate(flows):
            key=bytes(flow)
            if key in verified_flows:
                value=len(violations.get(key,()))
                self.last_invalid_aggregate_corrections+=int(features[i,column]!=value)
                features[i,column]=value
        return features,np.asarray(changed,bool)

    def finish_input(self):
        super().finish_input()
        self.raw_records.clear();self.views.clear();self.ranges.clear();self.range_count=0
        self.transport_states.clear()
        from runtime.protocol.link_context import LinkContext
        self.link_context=LinkContext()

    def stable_cohort(self,sid,now):
        if sid and sid.startswith('transport:'):
            # Generic transport cannot bootstrap by itself. At least three
            # independently observed persistent MQTT sessions must corroborate
            # an environment change. This remains a pseudo-benign assumption.
            token=(now,self.observation_serial)
            if self.mqtt_corroboration_cache is None or self.mqtt_corroboration_cache[0]!=token:
                mqtt=0
                for key in self.behavior_sessions:
                    if not key.startswith('transport:') and self.stable_cohort(key,now):mqtt+=1
                    if mqtt>=3:break
                self.mqtt_corroboration_cache=(token,mqtt>=3)
            return self.mqtt_corroboration_cache[1] and self.transport_candidate(sid,now)
        if not super().stable_cohort(sid,now):return False
        s=self.sessions.get(sid.rsplit(':',1)[0]) if sid else None
        return bool(s and s.first_error_time is None and not any(d.stopped for d in s.directions.values()))

    def legacy_cohort(self,sid,now):
        row=self.behavior_sessions.get(sid)
        if not row or sid.startswith('transport:'):return False
        s=self.sessions.get(sid.rsplit(':',1)[0])
        return bool(row['connect'] and row['accepted'] and row['message_count']>=3 and
            (row['disconnect'] or (not row['closed'] and now-row['first']>=self.profile['fast_close_seconds'])) and
            s and s.first_error_time is None and not any(d.stopped for d in s.directions.values()))
