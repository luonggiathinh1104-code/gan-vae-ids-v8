"""Benign-only protocol profiles with bounded, observed exchange evidence.

Never authorizes by port alone. Addresses/transaction IDs are temporary matching
keys only, never learned features or whitelists. Normal rechecks happen after
the frozen parent updates its references; these are not decoder early exits.
"""
from runtime.paths import RUNTIME_DIR
from collections import OrderedDict
from pathlib import Path
import hashlib,math
import dpkt,numpy as np
from runtime.io.portable_io import load_portable

FAMILIES=('DNS','NTP','ICMP','ARP')

def profile_vector(vector,family):
    v=np.asarray(vector,np.float32).copy()
    if family=='ARP':v[0]=28. # ARP message size, independent of Ethernet padding.
    else:v[3:5]=0. # Routing TTL/DSCP are not benign identities.
    if family=='NTP':v[8:12]=0. # Leap/stratum/poll/precision checked structurally, not a server fingerprint.
    return v

def packet_view(packet,link):
    """Conservative supported subset; other packets retain parent decisions."""
    try:
        from runtime.core.fast_packet import parse_packet_fast
        p=parse_packet_fast(packet if type(packet) is bytes else bytes(packet),int(link))
        if p.ethertype!=0x0806 and p.proto!=1 and not (p.proto==17 and (p.sport in (53,123) or p.dport in (53,123))):
            return None
        eth=dpkt.ethernet.Ethernet(packet) if link==1 else dpkt.sll.SLL(packet)
        net=eth.data;v=np.zeros(24,np.float32);v[0]=len(packet)
        if isinstance(net,dpkt.arp.ARP):
            a=net
            if a.hrd!=1 or a.pro!=2048 or a.hln!=6 or a.pln!=4 or a.op not in (1,2):return None
            if not any(a.spa) or a.spa==a.tpa or not any(a.sha) or a.sha[0]&1:return None
            if link==1 and bytes(a.sha)!=bytes(eth.src):return None
            v[1:5]=[a.hrd,a.pro,a.hln,a.pln];v[5]=a.op
            request=(bytes(a.spa),bytes(a.tpa),bytes(a.sha))
            response=(bytes(a.tpa),bytes(a.spa),bytes(a.tha))
            peer=tuple(sorted([bytes(a.spa),bytes(a.tpa)]))
            return dict(family='ARP',role=0 if a.op==1 else 1,vector=v,peer=peer,
                token=request if a.op==1 else response,bindings=[(bytes(a.spa),bytes(a.sha))],request=a.op==1)
        if not isinstance(net,dpkt.ip.IP) or net.offset or net.mf:return None
        obj=net.data;v[1]=net.len;v[2]=net.hl;v[3]=net.ttl;v[4]=net.tos
        if isinstance(obj,dpkt.udp.UDP) and 0 not in (obj.sport,obj.dport):
            data=bytes(obj.data);v[5]=len(data)
            peer=tuple(sorted([(bytes(net.src),obj.sport),(bytes(net.dst),obj.dport)]))
            if 53 in (obj.sport,obj.dport) and len(data)<=4096:
                d=dpkt.dns.DNS(data)
                if d.opcode or d.tc or len(d.qd)!=1 or d.rcode not in (0,3) or len(d.an)>32:return None
                q=d.qd[0];name=q.name.lower();labels=name.split('.')
                if q.cls!=1 or q.type not in (1,12,16,28,33) or not name or len(name)>253 or any(not x or len(x)>63 for x in labels):return None
                if (not d.qr and obj.dport!=53) or (d.qr and obj.sport!=53):return None
                v[6:18]=[q.type,q.cls,len(name),len(labels),max(map(len,labels)),len(d.an),len(d.ns),len(d.ar),d.rd,d.ra,d.aa,d.rcode]
                endpoints=(bytes(net.src),bytes(net.dst),obj.sport,obj.dport) if not d.qr else (bytes(net.dst),bytes(net.src),obj.dport,obj.sport)
                token=(endpoints,d.id,name,q.type,q.cls)
                return dict(family='DNS',role=int(d.qr),vector=v,peer=peer,token=token,request=not d.qr,bindings=[])
            if 123 in (obj.sport,obj.dport) and len(data)==48:
                version=(data[0]>>3)&7;mode=data[0]&7;leap=data[0]>>6
                if version not in (3,4) or mode not in (3,4) or leap==3:return None
                request=mode==3
                if (request and obj.dport!=123) or (not request and obj.sport!=123):return None
                if not request and (not 1<=data[1]<=15 or not any(data[32:40]) or not any(data[40:48])):return None
                nonce=data[40:48] if request else data[24:32]
                if not any(nonce):return None
                v[6:12]=[version,mode,leap,data[1],data[2],data[3]]
                endpoints=(bytes(net.src),bytes(net.dst),obj.sport,obj.dport) if request else (bytes(net.dst),bytes(net.src),obj.dport,obj.sport)
                return dict(family='NTP',role=0 if request else 1,vector=v,peer=peer,token=(endpoints,nonce),request=request,bindings=[])
        if isinstance(obj,dpkt.icmp.ICMP) and obj.type in (0,8) and obj.code==0 and isinstance(obj.data,dpkt.icmp.ICMP.Echo):
            if dpkt.in_cksum(bytes(obj))!=0:return None
            echo=obj.data;request=obj.type==8
            v[5:9]=[len(bytes(echo.data)),obj.type,obj.code,len(bytes(obj))]
            endpoints=(bytes(net.src),bytes(net.dst)) if request else (bytes(net.dst),bytes(net.src))
            token=(endpoints,echo.id,echo.seq,hashlib.sha256(bytes(echo.data)).digest())
            return dict(family='ICMP',role=0 if request else 1,vector=v,peer=tuple(sorted(endpoints)),token=token,request=request,bindings=[])
    except (dpkt.Error,ValueError,UnicodeError,IndexError,AttributeError,TypeError):
        return None
    return None

class ExchangeObserver:
    def __init__(self,artifact=None):
        self.artifact=artifact or {};self.records=OrderedDict();self.requests=OrderedDict();self.peers=OrderedDict();self.bindings=OrderedDict();self.global_rates={}
        self.stats=dict(parsed=0,matched=0,rate_blocks=0,binding_conflicts=0)
    def observe(self,packet,link,pid,now):
        x=packet_view(packet,link)
        if x is None:return
        x['vector']=profile_vector(x['vector'],x['family'])
        self.stats['parsed']+=1;family=x['family'];peer=(family,x['peer'])
        state=self.peers.get(peer)
        if state is None:state=dict(bucket=-1,count=0,blocked=-math.inf,pairs=0,last=now);self.peers[peer]=state
        if now-state['last']>300:state['pairs']=0
        state['last']=now;self.peers.move_to_end(peer)
        bucket=int(now)
        if state['bucket']!=bucket:state['bucket']=bucket;state['count']=0
        state['count']+=1
        global_rate=self.global_rates.setdefault(family,dict(bucket=-1,count=0,blocked=-math.inf))
        if global_rate['bucket']!=bucket:global_rate['bucket']=bucket;global_rate['count']=0
        global_rate['count']+=1
        caps=self.artifact.get('caps',{}).get(family)
        if caps and (state['count']>caps['peer'] or global_rate['count']>caps['global']):
            state['blocked']=now+30.;global_rate['blocked']=now+30.;self.stats['rate_blocks']+=1
        for address,mac in x['bindings']:
            binding=self.bindings.get(address)
            if binding is None or now-binding['last']>300:self.bindings[address]=dict(mac=mac,last=now,blocked=-math.inf)
            else:
                if binding['mac']!=mac:binding['blocked']=now+60.;state['pairs']=0;self.stats['binding_conflicts']+=1
                binding['last']=now
            self.bindings.move_to_end(address)
        x.update(pid=pid,time=now,state=state,global_rate=global_rate,matched=False,latency=None,
                 observed_peer_rate=state['count'],observed_global_rate=global_rate['count'])
        self.records[pid]=x
        key=(family,x['token'])
        if x['request']:
            self.requests[key]=(now,pid)
        else:
            query=self.requests.pop(key,None)
            if query is not None and 0<=now-query[0]<=5:
                state['pairs']+=1;x['matched']=True;x['latency']=now-query[0];self.stats['matched']+=1
                old=self.records.get(query[1])
                if old is not None:old['matched']=True;old['latency']=x['latency']
        for store,cap in [(self.records,4000),(self.requests,4096),(self.peers,4096),(self.bindings,2048)]:
            while len(store)>cap:store.popitem(last=False)
    def eligible(self,row,now):
        if not row['matched'] or row['state']['blocked']>=now or row['global_rate']['blocked']>=now:return False
        if row['family'] in ('ARP','ICMP') and row['state']['pairs']<3:return False
        if row['family']=='ARP':
            for address in row['peer']:
                b=self.bindings.get(address)
                if b is None or b['blocked']>=now:return False
        return True

class ProtocolProfiles:
    def __init__(self,artifact=None):
        self.artifact=load_portable(artifact or RUNTIME_DIR/'artifacts'/'benign_protocol.pkl')
        self.observer=ExchangeObserver(self.artifact)
    def observe(self,*args):self.observer.observe(*args)
    def predict(self,ids,now):
        accepted=np.zeros(len(ids),bool);scores=np.full(len(ids),np.inf);families=['']*len(ids)
        for j,pid in enumerate(ids):
            row=self.observer.records.get(pid)
            if row is None or row['family'] not in self.artifact['enabled'] or not self.observer.eligible(row,now):continue
            profile=self.artifact['profiles'].get((row['family'],row['role']))
            if profile is None:continue
            raw=row['vector'];cols=profile['constant_cols']
            if (np.abs(raw[cols]-profile['constant_values'])>1e-6).any():continue
            v=(np.log1p(raw)-profile['center'])/profile['scale']
            k=min(3,len(profile['tree'].data))
            distance=np.atleast_1d(profile['tree'].query(v,k=k,workers=1)[0])[-1]
            scores[j]=distance/profile['cut'];accepted[j]=scores[j]<=1.;families[j]=row['family']
        return accepted,scores,families
    def finish_input(self):self.observer=ExchangeObserver(self.artifact)
