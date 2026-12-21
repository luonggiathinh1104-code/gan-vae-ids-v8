"""Frozen benign-only MQTT context model. No attack labels or dataset routing.

Features are cumulative observed message relationships at buffer decision time.
Every packet is scored against its own role/payload/flags category. No model
decision is propagated from another packet, and no future window is inspected.
"""
from runtime.paths import RUNTIME_DIR
from pathlib import Path
from collections import OrderedDict,Counter
import math
import numpy as np
from runtime.core.eviction import clock_trim
from runtime.io.portable_io import load_portable
from runtime.protocol.reassembled_view import ReassembledInspector
from runtime.protocol.mqtt_session import tcp_record,string

_CTX_NAMES=('client_messages','server_messages','client_publishes','server_publishes','subscribe_messages',
    'topic_filters','wildcard_filters','pub_qos1','pub_qos2','pub_retained','accepted','disconnect','closed')
_LOG1P_LUT=np.log1p(np.arange(65536,dtype=np.float64)).astype(np.float32)
_LOG1P_LUT.setflags(write=False)
_LOG1P_LUT_LEN=len(_LOG1P_LUT)


def _log1p_f32(x):
    if type(x) is int and 0<=x<_LOG1P_LUT_LEN:
        return _LOG1P_LUT[x]
    if x is False:
        return _LOG1P_LUT[0]
    if x is True:
        return _LOG1P_LUT[1]
    return np.float32(math.log1p(x))


class ContextInspector(ReassembledInspector):
    def __init__(self):
        super().__init__()
        self.semantic=OrderedDict()
        self.context_rows=OrderedDict()
        self._vec_cache={}
    def state(self,sid):
        if sid not in self.semantic:self.semantic[sid]=Counter()
        self.semantic.move_to_end(sid)
        clock_trim(self.semantic, 4096, lambda k, _v: k == sid or self._is_protected_behavior_row(self.behavior_sessions.get(k, {})))
        return self.semantic[sid]
    def on_message(self,s,d,direction,frame,pids,now):
        super().on_message(s,d,direction,frame,pids,now)
        x=self.state(s.ident);k=frame[0]>>4;cl=direction==s.client_direction
        h=1
        while frame[h]&128:h+=1
        body=frame[h+1:]
        if k==3:
            x['client_publishes' if cl else 'server_publishes']+=1
            q=(frame[0]>>1)&3;x['pub_qos1']+=q==1;x['pub_qos2']+=q==2;x['pub_retained']+=bool(frame[0]&1)
        elif k==8:
            x['subscribe_messages']+=1;pos=2
            while pos<len(body):
                topic,pos=string(body,pos);pos+=1;x['topic_filters']+=1;x['wildcard_filters']+=int('+' in topic or '#' in topic)
    def observe(self,packet,link,pid,now):
        obs=super().observe(packet,link,pid,now);t=tcp_record(packet,link)
        if t and 1883 in (t['sport'],t['dport']) and obs.get('session_id'):
            sid=obs['session_id'];b=self.behavior_sessions.get(sid)
            sem=self.state(sid)
            if b is not None:
                c_key=(
                    b.get('client_messages',0),
                    b.get('server_messages',0),
                    sem.get('client_publishes',0),
                    sem.get('server_publishes',0),
                    sem.get('subscribe_messages',0),
                    sem.get('topic_filters',0),
                    sem.get('wildcard_filters',0),
                    sem.get('pub_qos1',0),
                    sem.get('pub_qos2',0),
                    sem.get('pub_retained',0),
                    bool(b.get('accepted',False)),
                    bool(b.get('disconnect',False)),
                    bool(b.get('closed',False)),
                )
            else:
                c_key=(
                    0, 0,
                    sem.get('client_publishes',0),
                    sem.get('server_publishes',0),
                    sem.get('subscribe_messages',0),
                    sem.get('topic_filters',0),
                    sem.get('wildcard_filters',0),
                    sem.get('pub_qos1',0),
                    sem.get('pub_qos2',0),
                    sem.get('pub_retained',0),
                    False, False, False,
                )
            cached=self._vec_cache.get(sid)
            if cached is not None and cached[0]==c_key:
                v=cached[1]
            else:
                v=np.empty(13,dtype=np.float32)
                for idx in range(13):
                    v[idx]=_log1p_f32(c_key[idx])
                if len(self._vec_cache)>8192:
                    self._vec_cache.clear()
                self._vec_cache[sid]=(c_key,v)
            cat=(int(t['dport']==1883),int(bool(t['payload'])),int(t['flags']&7))
            self.context_rows[pid]=(sid,cat,v)
            while len(self.context_rows)>4000:self.context_rows.popitem(last=False)
        return obs
    def stable_cohort(self,sid,now):
        if getattr(self,'adaptive_behavior',False) and self.semantic.get(sid,{}).get('wildcard_filters',0)!=0:
            return False
        return super().stable_cohort(sid,now)

    def finish_input(self):
        super().finish_input();self.semantic.clear();self.context_rows.clear();self._vec_cache.clear()

class BehaviorScorer:
    def __init__(self,artifact=None):
        self.artifact=load_portable(artifact or RUNTIME_DIR/'artifacts'/'mqtt_behavior.pkl')
        self._score_cache={}
        self._score_cache_cap=65536
    def score_pending(self,inspector,ids):
        ctx_rows=inspector.context_rows
        last={}
        for pid in ids:
            r=ctx_rows.get(pid)
            if r:last[r[0]]=r[2]
        scores=np.zeros(len(ids))
        groups={}
        for j,pid in enumerate(ids):
            r=ctx_rows.get(pid)
            if r:groups.setdefault(r[1],[]).append((j,last[r[0]]))
        art_groups=self.artifact['groups']
        cache=self._score_cache
        for cat,items in groups.items():
            state=art_groups.get(cat)
            if state is None:continue # unsupported is not automatic attack
            # Deduplicate exact float32 vectors within the category group and consult memo cache.
            uniq_keys={}
            miss_vecs=[]
            miss_keys=[]
            item_keys=[]
            for _,v in items:
                vb=v.tobytes()
                item_keys.append(vb)
                if vb not in uniq_keys:
                    ck=(cat,vb)
                    cv=cache.get(ck)
                    if cv is not None:
                        uniq_keys[vb]=cv
                    else:
                        uniq_keys[vb]=None
                        miss_keys.append(vb)
                        miss_vecs.append(v)
            if miss_vecs:
                x=np.asarray(miss_vecs)
                z=(x-state['center'])/state['scale']
                s=state['knn'].query(z,k=1,workers=1)[0]/state['cut']
                if len(cache)+len(miss_keys)>self._score_cache_cap:
                    cache.clear()
                for vb,sv in zip(miss_keys,s):
                    val=float(sv)
                    uniq_keys[vb]=val
                    cache[(cat,vb)]=val
            for (j,_),vb in zip(items,item_keys):
                scores[j]=uniq_keys[vb]
        return scores
