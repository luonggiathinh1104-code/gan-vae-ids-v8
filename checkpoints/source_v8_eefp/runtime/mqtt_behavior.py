"""Frozen benign-only MQTT context model. No attack labels or dataset routing.

Features are cumulative observed message relationships at buffer decision time.
Every packet is scored against its own role/payload/flags category. No model
decision is propagated from another packet, and no future window is inspected.
"""
from pathlib import Path
from collections import OrderedDict,Counter
import joblib
import numpy as np
from reassembled_view import ReassembledInspector
from mqtt_session import tcp_record,string

class ContextInspector(ReassembledInspector):
    def __init__(self):super().__init__();self.semantic=OrderedDict();self.context_rows=OrderedDict()
    def state(self,sid):
        if sid not in self.semantic:self.semantic[sid]=Counter()
        self.semantic.move_to_end(sid)
        while len(self.semantic)>4096:
            lim=len(self.semantic);checked=0
            while checked<lim:
                k,v=self.semantic.popitem(last=False)
                if not self._is_protected_behavior_row(self.behavior_sessions.get(k,{})):break
                self.semantic[k]=v
                checked+=1
            else:
                self.semantic.popitem(last=False)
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
            sid=obs['session_id'];b=self.behavior_sessions.get(sid,{})
            x=dict(self.state(sid),client_messages=b.get('client_messages',0),server_messages=b.get('server_messages',0),
                accepted=b.get('accepted',False),disconnect=b.get('disconnect',False),closed=b.get('closed',False))
            names=['client_messages','server_messages','client_publishes','server_publishes','subscribe_messages',
                   'topic_filters','wildcard_filters','pub_qos1','pub_qos2','pub_retained','accepted','disconnect','closed']
            v=np.log1p([x.get(k,0) for k in names]).astype('float32')
            cat=(int(t['dport']==1883),int(bool(t['payload'])),int(t['flags']&7))
            self.context_rows[pid]=(sid,cat,v)
            while len(self.context_rows)>4000:self.context_rows.popitem(last=False)
        return obs
    def finish_input(self):
        super().finish_input();self.semantic.clear();self.context_rows.clear()

class BehaviorScorer:
    def __init__(self,artifact=None):
        self.artifact=joblib.load(artifact or Path(__file__).resolve().parent/'mqtt_behavior.joblib')
    def score_pending(self,inspector,ids):
        last={}
        for pid in ids:
            r=inspector.context_rows.get(pid)
            if r:last[r[0]]=r[2]
        scores=np.zeros(len(ids))
        groups={}
        for j,pid in enumerate(ids):
            r=inspector.context_rows.get(pid)
            if r:groups.setdefault(r[1],[]).append((j,last[r[0]]))
        for cat,items in groups.items():
            state=self.artifact['groups'].get(cat)
            if state is None:continue # unsupported is not automatic attack
            x=np.asarray([v for _,v in items]);z=(x-state['center'])/state['scale']
            s=state['knn'].query(z,k=1,workers=1)[0]/state['cut']
            scores[[j for j,_ in items]]=s
        return scores
