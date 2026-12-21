"""Causal early-session and cross-connection benign companion heads."""
from collections import OrderedDict,deque
from pathlib import Path
import numpy as np,dpkt,struct
from features import record,canonicalize
OWN=[0,1,12,13,20,21,36,37,47,48,49,50,51,52,53,54]
EARLY=['prior_packets','age','gap','syn_seen','synack_seen','handshake_ack_seen',
       'connect_seen','connack_seen','prior_publish','prior_reverse_packets',
       'prior_payload_bytes','prior_max_payload','prior_invalid','prior_closed']
CHAIN=['prior_starts_5s','prior_starts_30s','prior_success_30s','prior_closed_30s',
       'prior_failed_30s','mean_observed_duration','since_previous_start',
       'prior_active_30s','distinct_destinations_30s','distinct_service_ports_30s']
HISTORY=EARLY+CHAIN+['prior_packets_1s_for_gate']
class History:
    def __init__(self):self.flows=OrderedDict();self.clients=OrderedDict();self.records=OrderedDict()
    def observe(self,packet,link,pid,now):
        raw,key,direction=record(packet,link)
        if not raw[6] or not raw[26]:return
        buf=packet if link==1 else b'\0'*12+struct.pack('!H',dpkt.sll.SLL(packet).ethtype)+packet[16:]
        ip=dpkt.ethernet.Ethernet(buf).data;tcp=ip.data
        if tcp.dport in (1883,8883):client,server,port=bytes(ip.src),bytes(ip.dst),tcp.dport
        else:client,server,port=bytes(ip.dst),bytes(ip.src),tcp.sport
        row=self.flows.pop(key,None)
        # A new SYN after a closed/expired flow starts a new connection epoch.
        fresh=row is None or now-row['last']>30 or (raw[15] and not raw[18] and row['closed'])
        if fresh:row=dict(first=now,last=now,n=0,syn=False,synack=False,ack=False,connect=False,connack=False,publish=0,dirs=[0,0],payload=0.,maximum=0.,invalid=False,closed=False,reset=False,times=deque(maxlen=128),server=server,port=int(port))
        client_rows=self.clients.pop(client,deque(maxlen=512))
        while client_rows and now-client_rows[0]['first']>30:client_rows.popleft()
        previous=[r for r in client_rows if r is not row]
        times=row['times']
        while times and now-times[0]>1:times.popleft()
        early=[row['n'],min(30,max(0,now-row['first'])),max(0,now-row['last']) if row['n'] else 0,
          row['syn'],row['synack'],row['ack'],row['connect'],row['connack'],row['publish'],
          row['dirs'][1-direction],row['payload'],row['maximum'],row['invalid'],row['closed']]
        chain=[sum(now-r['first']<=5 for r in previous),len(previous),sum(r['connack'] for r in previous),
          sum(r['closed'] for r in previous),sum((r['reset'] and not r['connack']) or (now-r['last']>10 and not r['closed'] and not r['connack']) for r in previous),
          np.mean([r['last']-r['first'] for r in previous]) if previous else 0,
          min(30,now-previous[-1]['first']) if previous else 30,
          sum(not r['closed'] and now-r['last']<=10 for r in previous),
          len({r['server'] for r in previous}),len({r['port'] for r in previous})]
        # Same admissibility gate for all four model ablations; no min age/count.
        completed_exchange=any(r['connect'] and r['connack'] and r['publish']>0 and r['closed'] and not r['invalid'] for r in previous)
        eligible=completed_exchange and not row['invalid'] and not row['closed'] and chain[4]==0 and (row['ack'] or row['connack'])
        flags=int((raw[14:20]>0).astype(int)@(2**np.arange(6)));group=flags*2+int(raw[12]>0)
        self.records[pid]=(np.r_[canonicalize(raw[None,:])[0,OWN],early,chain,[len(times)]].astype(np.float32),group,bool(eligible))
        while len(self.records)>4000:self.records.popitem(last=False)
        if fresh:client_rows.append(row)
        row['n']+=1;row['last']=now;row['dirs'][direction]+=1;row['payload']+=float(raw[12]);row['maximum']=max(row['maximum'],float(raw[12]));times.append(now)
        row['syn']|=bool(raw[15] and not raw[18]);row['synack']|=bool(raw[15] and raw[18])
        row['ack']|=bool(row['synack'] and raw[18] and not raw[15])
        row['connect']|=bool(raw[38]);row['connack']|=bool(raw[39] and not raw[50]);row['publish']+=int(raw[40])
        row['invalid']|=bool(raw[35]);row['closed']|=bool(raw[14] or raw[16]);row['reset']|=bool(raw[16])
        self.flows[key]=row;self.clients[client]=client_rows
        while len(self.flows)>4096:self.flows.popitem(last=False)
        while len(self.clients)>2048:self.clients.popitem(last=False)
class SessionQuality:
    def __init__(self):
        import joblib
        self.artifact=joblib.load(Path(__file__).with_suffix('.joblib'));self.history=History()
    def observe(self,*args):self.history.observe(*args)
    def predict(self,ids):
        accepted=np.zeros(len(ids),bool);scores=np.full(len(ids),np.inf)
        for j,pid in enumerate(ids):
            item=self.history.records.get(pid)
            if item is None or not item[2]:continue
            vector,key,_=item
            caps=self.artifact['caps']
            if vector[40]>caps['packet1s'] or vector[30]>caps['starts5s']:continue
            s=self.artifact['groups'].get(key)
            if s is None:continue
            v=np.log1p(vector[self.artifact['columns']]);d=s['tree'].query((v-s['center'])/s['scale'],k=s['k'])[0]
            scores[j]=float(np.max(d))/s['cut'];accepted[j]=scores[j]<=1
        return accepted,scores
    def finish_input(self):self.history=History()
