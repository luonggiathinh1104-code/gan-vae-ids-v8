"""Bounded TCP byte-stream inspection, independent of model scores and labels.

MQTT3.1 follows IBM; MQTT3.1.1 follows OASIS+Errata01. TLS and unsupported
versions are opaque. Missing capture bytes/resource caps are UNKNOWN, not
malformed. Only byte-owning packets receive protocol alerts; never ACKs.
"""
from collections import OrderedDict, Counter, deque
from dataclasses import dataclass, field
import hashlib
import struct
import dpkt
from functools import lru_cache

STANDARD='https://docs.oasis-open.org/mqtt/mqtt/v3.1.1/mqtt-v3.1.1.html'


@lru_cache(maxsize=1)
def _tcp_record_cached(packet,link):
    if link==113:
        s=dpkt.sll.SLL(packet)
        packet=b'\0'*12+struct.pack('!H',s.ethtype)+packet[16:]
    ip=dpkt.ethernet.Ethernet(packet).data
    tcp=getattr(ip,'data',None)
    if not isinstance(tcp,dpkt.tcp.TCP):return None
    # IP fragments cannot be interpreted as a complete TCP stream.
    if isinstance(ip,dpkt.ip.IP) and (ip.mf or ip.offset):return None
    src=(bytes(ip.src),int(tcp.sport));dst=(bytes(ip.dst),int(tcp.dport))
    endpoints=tuple(sorted([src,dst]));direction=int(src==endpoints[0])
    key=hashlib.blake2b(repr(('TCP',list(endpoints))).encode(),digest_size=16).hexdigest()
    client=src if int(tcp.dport)==1883 else dst
    server=dst if int(tcp.dport)==1883 else src
    group=hashlib.blake2b(repr((client[0],server[0],server[1])).encode(),digest_size=16).hexdigest()
    return dict(key=key,client_group=group,direction=direction,seq=int(tcp.seq),flags=int(tcp.flags),
        payload=bytes(tcp.data),sport=int(tcp.sport),dport=int(tcp.dport))


def tcp_record(packet,link):
    from runtime.core.fast_packet import parse_packet_fast
    p=parse_packet_fast(packet if type(packet) is bytes else bytes(packet),int(link))
    return p.tcp_info


class Invalid(ValueError):pass


def string(body,pos,utf=True):
    if pos+2>len(body):raise Invalid('short_length_prefixed_field')
    n=int.from_bytes(body[pos:pos+2],'big');pos+=2
    if pos+n>len(body):raise Invalid('field_exceeds_remaining_length')
    value=body[pos:pos+n]
    if utf:
        try:value=value.decode('utf-8')
        except UnicodeDecodeError:raise Invalid('invalid_utf8')
        if '\0' in value:raise Invalid('utf8_null')
    return value,pos+n


def topic(value,filter=False):
    if not value:raise Invalid('empty_topic')
    if not filter and ('+' in value or '#' in value):raise Invalid('wildcard_in_topic_name')
    if filter:
        pieces=value.split('/')
        if any(('+' in p and p!='+') or ('#' in p and (p!='#' or i!=len(pieces)-1)) for i,p in enumerate(pieces)):
            raise Invalid('invalid_topic_filter')


def validate(kind,flags,body,version):
    """Return CONNECT version, or raise only for definite wire violations."""
    expected=2 if kind in (6,8,10) else 0
    if kind in (0,15):raise Invalid('reserved_packet_type')
    if kind!=3 and flags not in ((expected,expected|8) if version==3 and kind in (6,8,10) else (expected,)):raise Invalid('reserved_fixed_flags')
    qos=(flags>>1)&3
    if kind==3 and (qos==3 or (version!=3 and qos==0 and flags&8)):raise Invalid('invalid_publish_flags')
    if kind==1:
        protocol,pos=string(body,0,False)
        if pos+4>len(body):raise Invalid('short_connect_header')
        level,cf=body[pos:pos+2];pos+=4
        if (protocol,level) not in [(b'MQTT',4),(b'MQTT',5),(b'MQIsdp',3)]:
            raise Invalid('invalid_protocol_name_or_level')
        if level not in (3,4):return level
        if cf&1:raise Invalid('connect_reserved_flag')
        if ((cf>>3)&3)==3 or (not cf&4 and cf&0x38) or (cf&64 and not cf&128):
            raise Invalid('invalid_connect_flags')
        client_id,pos=string(body,pos)
        if level==3 and not 1<=len(client_id.encode('utf-8'))<=23:raise Invalid('mqtt31_client_id_length')
        if not client_id and not cf&2:raise Invalid('empty_client_id_without_clean_session')
        if cf&4:
            value,pos=string(body,pos);topic(value)
            _,pos=string(body,pos,False)
        # MQTT3.1 permits legacy absent credentials despite flags; an existing
        # length-prefixed field must still be complete and structurally valid.
        if cf&128 and (level!=3 or pos<len(body)):_,pos=string(body,pos)
        if cf&64 and (level!=3 or pos<len(body)):_,pos=string(body,pos,False)
        if pos!=len(body):raise Invalid('connect_trailing_bytes')
        return level
    if version not in (None,3,4):return version
    if kind==2:
        if len(body)!=2:raise Invalid('connack_length')
        if body[0]&0xfe or body[1]>5 or (body[1]!=0 and body[0]!=0):raise Invalid('invalid_connack_fields')
        if version==3 and body[0]!=0:raise Invalid('mqtt31_connack_unused_bits')
    elif kind==3:
        value,pos=string(body,0);topic(value)
        if qos:
            if pos+2>len(body) or int.from_bytes(body[pos:pos+2],'big')==0:raise Invalid('invalid_packet_identifier')
    elif kind in (4,5,6,7,11):
        if len(body)!=2:raise Invalid('ack_length')
        if int.from_bytes(body,'big')==0:raise Invalid('zero_packet_identifier')
    elif kind in (8,9,10):
        if len(body)<3 or int.from_bytes(body[:2],'big')==0:raise Invalid('invalid_subscription_identifier_or_length')
        pos=2
        if kind==9:
            if any(x not in (0,1,2,128) for x in body[2:]):raise Invalid('invalid_suback_code')
        else:
            while pos<len(body):
                value,pos=string(body,pos);topic(value,True)
                if kind==8:
                    if pos>=len(body) or body[pos]>2:raise Invalid('invalid_subscription_qos')
                    pos+=1
    elif kind in (12,13,14) and body:raise Invalid('nonempty_zero_length_control')
    return version


@dataclass
class Direction:
    origin: int=None
    next_offset: int=0
    consumed: int=0
    data: bytearray=field(default_factory=bytearray)
    owners: deque=field(default_factory=deque)
    future: dict=field(default_factory=dict)
    history: bytearray=field(default_factory=bytearray)
    history_start: int=0
    messages_seen: int=0
    anchored: bool=False
    stopped: bool=False

    def bytes_held(self):return len(self.data)+len(self.history)+sum(len(v[0]) for v in self.future.values())


@dataclass
class Session:
    ident: str
    last: float
    client_isn: int=None
    client_direction: int=None
    syn_seen: bool=False
    clean_session: bool=None
    connected: bool=False
    accepted: bool=False
    published: bool=False
    disconnected: bool=False
    version: int=None
    first_time: float=None
    first_error_time: float=None
    directions: dict=field(default_factory=dict)


class MQTTInspector:
    def __init__(self,max_connections=4096,max_bytes=65536,max_segments=128,idle_seconds=120.,global_bytes=8*1024*1024):
        self.sessions=OrderedDict();self.records=OrderedDict();self.events=deque(maxlen=8192)
        self.max_connections=max_connections;self.max_bytes=max_bytes;self.max_segments=max_segments
        self.idle_seconds=idle_seconds;self.global_bytes=global_bytes;self.serial=0;self.counts=Counter()
        self._retained_bytes=0
        self.adaptive_behavior=False
        self.subscriptions=OrderedDict() # global bounded, eviction means unknown

    def _unknown(self,d,reason):
        for _,_,pid in d.owners:
            r=self.records.get(pid)
            if r and not r['error']:r.update(status=reason,core_allowed=False)
        for _,pid in d.future.values():
            r=self.records.get(pid)
            if r and not r['error']:r.update(status=reason,core_allowed=False)
        d.data.clear();d.owners.clear();d.future.clear();d.history.clear();d.stopped=True
        self.counts[reason]+=1

    def _error(self,s,d,pids,reason,now):
        pids=sorted(set(pids))
        for pid in pids:
            r=self.records.get(pid)
            if r:
                r['error']=True;r['core_allowed']=False;r['status']='mqtt_violation'
                if reason not in r['reasons']:r['reasons'].append(reason)
        if s.first_error_time is None:s.first_error_time=now
        self.events.append(dict(session_id=s.ident,packet_ids=pids,reason=reason,clock=now,
            since_first_packet=now-s.first_time,confirmed_attack=False))
        self.counts['protocol_events']+=1
        # Cannot safely find boundaries after a framing error. Subsequent
        # payload is unverified, without copying the connection's attack label.
        self._unknown(d,'quarantined_after_protocol_error')

    def _owners(self,d,length):
        return [pid for start,end,pid in d.owners if start<d.consumed+length and end>d.consumed]

    def _parse(self,s,d,now,direction):
        while d.data and not d.stopped:
            kind=d.data[0]>>4;flags=d.data[0]&15
            if kind in (0,15):
                if d.anchored:self._error(s,d,self._owners(d,1),'reserved_packet_type',now)
                else:self._unknown(d,'unverified_midstream')
                return
            length=0;header=None;mult=1
            for j in range(1,min(len(d.data),5)):
                byte=d.data[j];length+=(byte&127)*mult;mult<<=7
                if not byte&128:header=j+1;break
            if header is None:
                if len(d.data)>=5:
                    if d.anchored:self._error(s,d,self._owners(d,5),'remaining_length_more_than_four_bytes',now)
                    else:self._unknown(d,'unverified_midstream')
                return
            total=header+length
            expected=2 if kind in (6,8,10) else 0
            immediate=None
            if kind!=3 and flags not in ((expected,expected|8) if s.version==3 and kind in (6,8,10) else (expected,)):immediate='reserved_fixed_flags'
            if kind==3 and (((flags>>1)&3)==3 or (s.version!=3 and ((flags>>1)&3)==0 and flags&8)):immediate='invalid_publish_flags'
            if (s.version in (None,3,4)) and ((kind in (12,13,14) and length!=0) or (kind in (2,4,5,6,7,11) and length!=2)):
                immediate='invalid_control_remaining_length'
            if immediate and d.anchored:
                self._error(s,d,self._owners(d,header),immediate,now);return
            if total>self.max_bytes:
                self._unknown(d,'message_exceeds_resource_cap');return
            if len(d.data)<total:return
            pids=self._owners(d,total)
            frame=bytes(d.data[:total])
            try:
                body=frame[header:]
                level=validate(kind,flags,body,s.version)
                if d.anchored:
                    if kind==1 and s.connected:raise Invalid('second_connect_in_session')
                    if kind==1 and direction!=s.client_direction:raise Invalid('server_sent_connect')
                    if s.disconnected:raise Invalid('message_after_disconnect')
                    if s.syn_seen and direction==s.client_direction and not s.connected and kind!=1:raise Invalid('first_client_message_not_connect')
                    if level in (None,3,4):self._session_validate(s,d,direction,kind,body)
            except Invalid as exc:
                if d.anchored:self._error(s,d,pids,str(exc),now)
                else:self._unknown(d,'unverified_midstream')
                return
            if kind==1:
                s.version=level;s.connected=True
                if level in (3,4):
                    _,pos=string(body,0,False);s.clean_session=bool(body[pos+1]&2)
            if level not in (None,3,4):
                self._unknown(d,'unsupported_mqtt_version');return
            if kind==14:s.disconnected=True
            if kind==2 and direction!=s.client_direction and len(body)==2 and body[1]==0:s.accepted=True
            if kind==3 and direction==s.client_direction:s.published=True
            self._session_remember(s,direction,kind,body)
            d.messages_seen+=1
            self.on_message(s,d,direction,frame,pids,now)
            split=len(set(pids))>1
            for pid in pids:
                r=self.records.get(pid)
                if r and not r['error']:
                    r['messages']+=1;r['split_message']=r['split_message'] or split
                    r.update(status='mqtt_valid',core_allowed=True)
            self.counts['valid_messages']+=1;self.counts['split_messages']+=int(split)
            d.anchored=True;del d.data[:total];d.consumed+=total
            while d.owners and d.owners[0][1]<=d.consumed:d.owners.popleft()
        if d.data:
            for _,_,pid in d.owners:
                r=self.records.get(pid)
                if r and not r['error']:r.update(status='incomplete_mqtt',core_allowed=False)

    def _session_validate(self,s,d,direction,kind,body):
        client=direction==s.client_direction
        # MQTT 3.1.1 table 2.1: these packet types have only one legal sender.
        if client and kind in (2,9,11,13):raise Invalid('server_only_packet_from_client')
        if not client and kind in (1,8,10,12,14):raise Invalid('client_only_packet_from_server')
        # Require a captured TCP start, not merely a guessed MQTT boundary.
        if s.syn_seen and not client and d.messages_seen==0 and kind!=2:
            raise Invalid('first_server_message_not_connack')
        if kind==2 and s.clean_session is True and body[0]&1:
            raise Invalid('session_present_with_clean_session')
        if kind==9:
            key=(s.ident,int.from_bytes(body[:2],'big'))
            requested=self.subscriptions.get(key)
            # Missing/evicted requests are unknown; never fabricate an error.
            if requested is not None:
                if len(body)-2!=len(requested):raise Invalid('suback_return_count_mismatch')
                if any(grant!=128 and grant>wanted for grant,wanted in zip(body[2:],requested)):
                    raise Invalid('suback_qos_exceeds_requested')

    def _session_remember(self,s,direction,kind,body):
        if s.version not in (None,4):return
        if kind==8 and direction==s.client_direction:
            pos=2;requested=[]
            while pos<len(body):
                _,pos=string(body,pos);requested.append(body[pos]);pos+=1
            key=(s.ident,int.from_bytes(body[:2],'big'))
            # Bound both transaction count AND values per transaction. Large
            # valid requests lose correlation, not their syntax validity.
            if len(requested)<=256:
                self.subscriptions[key]=tuple(requested);self.subscriptions.move_to_end(key)
                while len(self.subscriptions)>1024:self.subscriptions.popitem(last=False)
            else:self.subscriptions.pop(key,None)
        elif kind==9 and direction!=s.client_direction:
            self.subscriptions.pop((s.ident,int.from_bytes(body[:2],'big')),None)

    def _is_protected_session(self,s):
        total_msgs=sum(d.messages_seen for d in s.directions.values())
        no_error=s.first_error_time is None and not s.disconnected and not any(d.stopped for d in s.directions.values())
        if getattr(self,'adaptive_behavior',False):
            handshake_clean=bool(s.connected and s.accepted and s.published and no_error and total_msgs>=3)
            elapsed=max(0.0,s.last-(s.first_time if s.first_time is not None else s.last))
            midstream_clean=bool(
                not s.connected and not s.syn_seen and s.published and no_error
                and total_msgs>=3 and elapsed>=2.0 and (total_msgs/max(1.0,elapsed))<=20.0
            )
            return handshake_clean or midstream_clean
        return bool(
            s.connected and s.accepted and not s.disconnected and s.first_error_time is None
            and total_msgs>=2
            and not any(d.stopped for d in s.directions.values())
        )

    def _pop_evict_session(self, prefer_bytes=False, keep_key=None):
        from runtime.core.eviction import clock_evict_one
        if not prefer_bytes:
            k, s, _ = clock_evict_one(
                self.sessions,
                lambda k, s: k == keep_key or self._is_protected_session(s),
            )
            return k, s
        # First pass: unprotected sessions holding retained bytes
        k, s, fell_back = clock_evict_one(
            self.sessions,
            lambda k, s: k == keep_key or self._is_protected_session(s) or not any(d.bytes_held() for d in s.directions.values()),
        )
        if not fell_back:
            return k, s
        # Re-insert fallback and try second pass: any session holding retained bytes
        self.sessions[k] = s
        self.sessions.move_to_end(k, last=False)
        k, s, _ = clock_evict_one(
            self.sessions,
            lambda k, s: k == keep_key or not any(d.bytes_held() for d in s.directions.values()),
        )
        return k, s

    def inspect(self,packet,link,pid,now):
        parse_err=False
        try:info=tcp_record(packet,link)
        except (ValueError,dpkt.Error,IndexError,struct.error):info=None;parse_err=True
        key=info['key'] if info else None
        previous=self.sessions.get(key)
        before=sum(d.bytes_held() for d in previous.directions.values()) if previous else 0
        obs=self._inspect(packet,link,pid,now,pre_info=info,pre_err=parse_err)
        current=self.sessions.get(key)
        after=sum(d.bytes_held() for d in current.directions.values()) if current else 0
        self._retained_bytes+=after-before
        while self._retained_bytes>self.global_bytes and self.sessions:
            _,s=self._pop_evict_session(prefer_bytes=True)
            self._retained_bytes-=sum(d.bytes_held() for d in s.directions.values())
            for d in s.directions.values():self._unknown(d,'global_resource_cap')
        return obs

    def _inspect(self,packet,link,pid,now,pre_info=...,pre_err=False):
        obs=dict(packet_id=int(pid),session_id=None,status='not_plain_mqtt',error=False,
            reasons=[],core_allowed=True,messages=0,split_message=False,retransmission=False,payload_bytes=0)
        self.records[pid]=obs
        while len(self.records)>4000:self.records.popitem(last=False)
        if pre_info is ...:
            try:t=tcp_record(packet,link)
            except (ValueError,dpkt.Error,IndexError,struct.error):
                obs.update(status='unparsed_transport',core_allowed=False);return obs
        elif pre_err:
            obs.update(status='unparsed_transport',core_allowed=False);return obs
        else:
            t=pre_info
        if t is None:return obs
        payload=t['payload'];obs['payload_bytes']=len(payload)
        if 1883 not in (t['sport'],t['dport']):
            if 8883 in (t['sport'],t['dport']):obs['status']='opaque_tls'
            return obs
        key=t['key'];direction=t['direction'];syn=bool(t['flags']&2);ack=bool(t['flags']&16)
        s=self.sessions.get(key)
        if s is not None and (now-s.last>self.idle_seconds or (syn and not ack and s.client_isn!=t['seq'])):
            for d in s.directions.values():self._unknown(d,'connection_replaced')
            del self.sessions[key];s=None
        if s is None:
            self.serial+=1
            s=Session(ident=key+':'+str(self.serial),last=now,first_time=now,
                client_direction=direction if t['dport']==1883 else 1-direction)
            self.sessions[key]=s
            self._bound(keep_key=key)
        s.last=now;self.sessions.move_to_end(key);obs['session_id']=s.ident
        if syn and not ack:s.client_isn=t['seq'];s.syn_seen=True
        d=s.directions.setdefault(direction,Direction())
        if syn and d.origin is None:
            d.origin=(t['seq']+1)&0xffffffff;d.anchored=True
        if not payload:
            obs['status']='tcp_control_no_payload'
            if t['flags']&4:
                for v in s.directions.values():self._unknown(v,'tcp_reset_incomplete')
            return obs
        obs.update(status='incomplete_mqtt',core_allowed=False)
        if d.stopped:
            obs['status']='unverified_after_stream_stop';return obs
        seq=(t['seq']+int(syn))&0xffffffff
        if d.origin is None:d.origin=seq
        offset=(seq-d.origin)&0xffffffff
        if offset>=2**31:offset-=2**32
        if offset<0:
            self._unknown(d,'capture_missing_stream_start');obs['status']='capture_missing_stream_start';return obs
        if offset<d.next_offset:
            duplicate=min(len(payload),d.next_offset-offset)
            h=offset-d.history_start
            if h>=0 and h+duplicate<=len(d.history) and bytes(d.history[h:h+duplicate])!=payload[:duplicate]:
                self._unknown(d,'conflicting_tcp_overlap');obs['status']='conflicting_tcp_overlap';return obs
            obs['retransmission']=True;self.counts['retransmissions']+=1
            payload=payload[duplicate:];offset+=duplicate
            if not payload:
                obs.update(status='tcp_retransmission',core_allowed=False);return obs
        if offset>d.next_offset:
            old=d.future.get(offset)
            if old and old[0]!=payload:
                self._unknown(d,'conflicting_tcp_overlap');return obs
            if old:
                obs.update(status='tcp_retransmission',retransmission=True)
                self.counts['retransmissions']+=1;return obs
            d.future[offset]=(payload,pid);obs['status']='tcp_gap_pending'
            if len(d.future)>self.max_segments or d.bytes_held()+len(payload)>self.max_bytes:
                self._unknown(d,'reassembly_resource_cap')
            self._bound(True);return obs
        self._append(d,payload,pid)
        while d.future:
            start=min(d.future)
            if start>d.next_offset:break
            data,owner=d.future.pop(start);trim=max(0,d.next_offset-start)
            h=start-d.history_start
            overlap=min(trim,len(data))
            if overlap and h>=0 and h+overlap<=len(d.history) and bytes(d.history[h:h+overlap])!=data[:overlap]:
                self._unknown(d,'conflicting_tcp_overlap');return obs
            if trim<len(data):self._append(d,data[trim:],owner)
        if len(d.data)>self.max_bytes:self._unknown(d,'reassembly_resource_cap')
        else:self._parse(s,d,now,direction)
        if d.data and not d.stopped:
            for _,_,owner in d.owners:
                r=self.records.get(owner)
                if r and not r['error']:r.update(status='incomplete_mqtt',core_allowed=False)
        self._bound(True);return obs

    def _append(self,d,data,pid):
        if len(d.owners)>=self.max_segments:
            self._unknown(d,'reassembly_segment_cap')
            r=self.records.get(pid)
            if r:r.update(status='reassembly_segment_cap',core_allowed=False)
            return
        start=d.next_offset;d.data.extend(data);d.next_offset+=len(data)
        d.owners.append((start,d.next_offset,pid));d.history.extend(data)
        if len(d.history)>4096:
            trim=len(d.history)-4096;del d.history[:trim];d.history_start+=trim

    def on_message(self,session,direction_state,direction,frame,packet_ids,now):
        """Semantic consumers override this; called once per TCP byte-range."""
        pass

    def _bound(self,count_payload=False,keep_key=None):
        while len(self.sessions)>self.max_connections:
            _,s=self._pop_evict_session(prefer_bytes=False,keep_key=keep_key)
            self._retained_bytes-=sum(d.bytes_held() for d in s.directions.values())
            self.counts['connection_resource_cap_protected' if self._is_protected_session(s) else 'connection_resource_cap_unprotected']+=1
            for d in s.directions.values():self._unknown(d,'connection_resource_cap')
        # Enforce a global retained-byte cap on every payload, without treating
        # resource exhaustion as proof of malformed MQTT.
        self.counts['payload_packets']+=int(count_payload)

    def finish_input(self):
        for s in self.sessions.values():
            for d in s.directions.values():
                if d.data or d.future:self._unknown(d,'capture_ended_incomplete')
        self.sessions.clear()
        self.subscriptions.clear()
        self._retained_bytes=0

    def summary(self):
        return dict(counts=dict(self.counts),active_connections=len(self.sessions),max_connections=self.max_connections,
            retained_payload_bytes=sum(d.bytes_held() for s in self.sessions.values() for d in s.directions.values()),
            global_bytes_limit=self.global_bytes,standard=STANDARD,
            semantics='Protocol violation is an anomaly signal, not a confirmed attack label.')
