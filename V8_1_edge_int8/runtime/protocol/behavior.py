"""Bounded, unlabeled MQTT session evidence. An alarm is not a true label."""
from runtime.paths import RUNTIME_DIR
from collections import OrderedDict,deque,Counter
import hashlib
import json
from pathlib import Path
from runtime.core.eviction import clock_trim
from runtime.protocol.mqtt_session import MQTTInspector,tcp_record

HERE=RUNTIME_DIR


class BehaviorInspector(MQTTInspector):
    def __init__(self,profile=None):
        super().__init__()
        self.profile=profile if isinstance(profile,dict) else json.loads((Path(profile) if profile else HERE/'behavior_profile.json').read_text())
        self.behavior_sessions=OrderedDict();self.recent=OrderedDict();self.risk_until=OrderedDict()
        self.empty_tcp_sids=OrderedDict();self.stalled_conn_sids=OrderedDict()
        self.behavior_events=deque(maxlen=8192);self.behavior_counts=Counter();self.current=None
        self.closed_durations=[];self.unclean_durations=[];self.window_counts=Counter()

    def _is_protected_behavior_row(self,row):
        if getattr(self,'adaptive_behavior',False):
            if row.get('transport',False) or row.get('closed',False) or not row.get('publish',False) or row.get('message_count',0)<3:
                return False
            handshake_clean=bool(row.get('connect',False) and row.get('accepted',False))
            first=row.get('first')
            last=row.get('last')
            elapsed=max(0.0,(last-first) if (first is not None and last is not None) else 0.0)
            midstream_clean=bool(
                not row.get('connect',False) and not row.get('syn_seen',False)
                and elapsed>=2.0 and (row.get('message_count',0)/max(1.0,elapsed))<=20.0
            )
            return handshake_clean or midstream_clean
        return bool(
            not row.get('transport',False)
            and row.get('connect',False)
            and row.get('accepted',False)
            and not row.get('closed',False)
            and row.get('message_count',0)>=2
        )

    def _trim_behavior_sessions(self, keep_key=None):
        unprot, prot = clock_trim(
            self.behavior_sessions,
            self.max_connections,
            lambda k, row: k == keep_key or self._is_protected_behavior_row(row),
        )
        if unprot:
            self.behavior_counts['behavior_evict_unprotected'] += unprot
        if prot:
            self.behavior_counts['behavior_evict_protected'] += prot

    def _row(self,s):
        if s.ident not in self.behavior_sessions:
            self.behavior_sessions[s.ident]=dict(first=s.first_time,last=s.last,syn_seen=bool(s.syn_seen),connect=False,publish=False,subscribe=False,disconnect=False,
                closed=False,accepted=False,message_count=0,client_messages=0,server_messages=0,ping_requests=0,ping_responses=0,group=self.current['group'] if self.current else None,owners=deque(maxlen=128))
        self.behavior_sessions[s.ident]['version']=s.version
        self.behavior_sessions[s.ident]['syn_seen']=bool(s.syn_seen)
        self.behavior_sessions.move_to_end(s.ident)
        self._trim_behavior_sessions(keep_key=s.ident)
        return self.behavior_sessions[s.ident]

    def _track_group_sid(self,store,group,sid,now,horizon):
        d=store.get(group)
        if d is None:
            d=OrderedDict()
            store[group]=d
        else:
            cutoff=now-horizon
            while d:
                _,ts=next(iter(d.items()))
                if ts>=cutoff:break
                d.popitem(last=False)
        d[sid]=now
        d.move_to_end(sid)
        while len(d)>256:d.popitem(last=False)
        store.move_to_end(group)
        while len(store)>4096:store.popitem(last=False)

    def _prune_group_store(self,store,group,now,horizon):
        d=store.get(group)
        if not d:return 0
        cutoff=now-horizon
        while d:
            _,ts=next(iter(d.items()))
            if ts>=cutoff:break
            d.popitem(last=False)
        return len(d)

    def on_message(self,s,d,direction,frame,pids,now):
        row=self._row(s);kind=frame[0]>>4;client=direction==s.client_direction
        row['last']=now;row['syn_seen']=bool(s.syn_seen)
        row['message_count']+=1
        row['client_messages' if client else 'server_messages']+=1
        if kind==12 and client:row['ping_requests']+=1
        if kind==13 and not client:row['ping_responses']+=1
        if not client and kind==2 and frame[-1]==0:row['accepted']=True
        if client and kind==1:row['connect']=True
        if client and kind==3:row['publish']=True;row['owners'].extend(pids)
        if client and kind in (8,10):row['subscribe']=True
        if client and kind==14:row['disconnect']=True
        if getattr(self,'adaptive_behavior',False) and row.get('group'):
            grp=row['group']
            horizon=float(self.profile.get('horizon_seconds',30.0))
            if grp in self.empty_tcp_sids:
                self.empty_tcp_sids[grp].pop(s.ident,None)
            active_app=bool(row['publish'] or row['subscribe'] or row['ping_requests']>0 or row['disconnect'])
            if client and kind==1 and not active_app:
                self._track_group_sid(self.stalled_conn_sids,grp,s.ident,now,horizon)
            elif active_app and grp in self.stalled_conn_sids:
                self.stalled_conn_sids[grp].pop(s.ident,None)

    def observe(self,packet,link,pid,now):
        try:info=tcp_record(packet,link)
        except Exception:info=None
        if info:
            # IPs are grouping keys only, never numerical model inputs.
            self.current=dict(group=info['client_group'])
        else:self.current=None
        obs=self.inspect(packet,link,pid,now)
        if not info or not obs['session_id']:return obs
        s=self.sessions.get(info['key'])
        if s is None:return obs
        row=self._row(s);client=info['direction']==s.client_direction
        row['last']=now;row['syn_seen']=bool(s.syn_seen)
        if getattr(self,'adaptive_behavior',False) and row['message_count']==0 and row.get('group') and not row.get('transport',False):
            self._track_group_sid(self.empty_tcp_sids,row['group'],s.ident,now,float(self.profile.get('horizon_seconds',30.0)))
        if client and info['flags']&5 and not row['closed']:
            row['closed']=True;duration=max(0.,now-row['first'])
            if row['connect'] and row['publish']:
                if row['disconnect']:
                    if len(self.closed_durations)<100000:self.closed_durations.append(duration)
                else:
                    if len(self.unclean_durations)<100000:self.unclean_durations.append(duration)
                    self.window_counts[int(now//self.profile['horizon_seconds'])]+=1
                    if duration<=self.profile['fast_close_seconds']:self._unclean(row,s,pid,now,duration)
        return obs

    def _unclean(self,row,s,pid,now,duration):
        group=row['group'];events=self.recent.setdefault(group,deque(maxlen=256))
        while events and now-events[0][0]>self.profile['horizon_seconds']:events.popleft()
        events.append((now,s.ident));self.recent.move_to_end(group)
        while len(self.recent)>4096:self.recent.popitem(last=False)
        self.behavior_counts['fast_unclean_publish_sessions']+=1
        if len(events)>=self.profile['minimum_repeated_sessions']:
            self.risk_until[group]=now+self.profile['horizon_seconds'];self.risk_until.move_to_end(group)
            while len(self.risk_until)>4096:self.risk_until.popitem(last=False)
            self.behavior_events.append(dict(event_id=self.behavior_counts['session_risk_events']+1,clock=float(now),session_id=s.ident,packet_id=int(pid),
                recent_distinct_sessions=len(events),duration=float(duration),reason='repeated_fast_unclean_publish_sessions',
                evidence='Completed client CONNECT and PUBLISH, early TCP close without MQTT DISCONNECT, repeated across sessions.',
                confirmed_attack=False,changes_packet_labels=False))
            self.behavior_counts['session_risk_events']+=1

    def risk(self,sid,now):
        row=self.behavior_sessions.get(sid)
        return bool(row and row['group'] is not None and self.risk_until.get(row['group'],-1)>=now)

    def own_unclean(self,sid):
        row=self.behavior_sessions.get(sid)
        return bool(row and row['connect'] and row['publish'] and row['closed'] and not row['disconnect'])

    def stable_cohort(self,sid,now):
        row=self.behavior_sessions.get(sid)
        original=bool(row and row['connect'] and row['accepted'] and row['message_count']>=3 and
            (row['disconnect'] or (not row['closed'] and now-row['first']>=self.profile['fast_close_seconds'])))
        # Missing handshake is not benign evidence. A midstream candidate
        # additionally needs sustained bidirectional application exchanges.
        midstream=bool(row and not row['closed'] and row['publish'] and row['message_count']>=20 and
            now-row['first']>=self.profile['horizon_seconds'] and row['client_messages']>=3 and row['server_messages']>=3 and
            ((row['ping_requests']>=3 and row['ping_responses']>=3) or row['accepted']))
        if getattr(self,'adaptive_behavior',False):
            first_ts=row['first'] if (row and row.get('first') is not None) else now
            last_ts=row['last'] if (row and row.get('last') is not None) else first_ts
            active_elapsed=max(0.0,last_ts-first_ts)
            midstream_qos0=bool(
                row and not row.get('transport',False) and not row['connect'] and not row.get('syn_seen',False)
                and not row['closed'] and row['publish'] and row['message_count']>=5
                and active_elapsed>=5.0 and (row['message_count']/max(1.0,active_elapsed))<=20.0
            )
            return original or midstream or midstream_qos0
        return original or midstream

    def core_allowed(self,pid,now):
        obs=self.records.get(int(pid))
        if obs is None:return False
        # A shared actor/NAT address alone is insufficient to remove an
        # otherwise valid persistent or cleanly closed connection from core.
        block=self.risk(obs['session_id'],now) and self.own_unclean(obs['session_id'])
        return bool(obs['core_allowed'] and not block)

    def summary(self):
        return dict(**super().summary(),behavior=dict(self.behavior_counts),
            semantic='Repeated unclean MQTT publishers are an anomaly hypothesis; no ACK/CONNACK label propagation.',
            profile=self.profile)

    def burst_session_anomaly(self,sid,now,threshold=10):
        if not getattr(self,'adaptive_behavior',False):return False,None
        row=self.behavior_sessions.get(sid)
        if not row or row.get('transport',False) or row.get('group') is None:return False,None
        group=row['group']
        horizon=float(self.profile.get('horizon_seconds',30.0))
        if row.get('message_count',0)==0:
            if self._prune_group_store(self.empty_tcp_sids,group,now,horizon)>=threshold:
                return True,'empty_tcp_burst'
        elif (
            row.get('connect',False)
            and not row.get('publish',False)
            and not row.get('subscribe',False)
            and row.get('ping_requests',0)==0
            and not row.get('disconnect',False)
        ):
            if self._prune_group_store(self.stalled_conn_sids,group,now,horizon)>=threshold:
                return True,'stalled_connect_burst'
        return False,None

    def finish_input(self):
        super().finish_input()
        self.behavior_sessions.clear();self.recent.clear();self.risk_until.clear()
        self.empty_tcp_sids.clear();self.stalled_conn_sids.clear()
