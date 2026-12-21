"""Bounded flow-specific MPEG-TS pseudo-reference; never authorizes by port.
H.222.0 framing, CRC-checked PAT/PMT and declared PES plus continuity evidence.
This is protocol evidence, not authentication or a guarantee of benign intent.
"""
from collections import OrderedDict,deque
import hashlib
import dpkt,numpy as np
from runtime.drift.target_reference import TargetReference, apply_anti_ratchet_cuts, collect_active_refs

# MPEG-2 CRC-32 (non-reflected, init all ones, no final xor).
def _entry(i):
 c=i<<24
 for _ in range(8):c=((c<<1)^0x04c11db7 if c&0x80000000 else c<<1)&0xffffffff
 return c
CRC=tuple(_entry(i) for i in range(256))
def crc(data):
 c=0xffffffff
 for b in data:c=((c<<8)&0xffffffff)^CRC[((c>>24)^b)&255]
 return c

def frames(data):
 if not data or len(data)%188 or len(data)>7*188:return None
 out=[]
 for off in range(0,len(data),188):
  t=data[off:off+188]
  if t[0]!=0x47 or t[1]&0x80 or t[3]&0xc0:return None
  af=(t[3]>>4)&3
  if not af:return None
  pos=4;discontinuity=False
  if af&2:
   size=t[4]
   if size>183 or (af==2 and size!=183) or (af==3 and size>182):return None
   if size:discontinuity=bool(t[5]&0x80)
   pos=5+size
  out.append((((t[1]&31)<<8)|t[2],t[3]&15,bool(t[1]&64),bool(af&1),discontinuity,t[pos:] if af&1 else b'',hashlib.blake2b(t,digest_size=8).digest()))
 return out

def section(payload,table):
 if not payload:return None
 pos=1+payload[0]
 if pos+3>len(payload):return None
 s=payload[pos:];size=3+(((s[1]&15)<<8)|s[2])
 if s[0]!=table or not s[1]&0x80 or not 12<=size<=1024 or size>len(s):return None
 s=s[:size]
 if not s[5]&1 or s[6]!=0 or s[7]!=0 or crc(s):return None
 return s

class MediaTarget:
 def __init__(self):
  from runtime.config_loader import get_config
  self.records=OrderedDict();self.flows=OrderedDict();self.refs=OrderedDict();self.window=0;self._cached_collect=None
  self.fitter=TargetReference();self.fitter.policy.update(get_config()['drift_adaptation']['media_target'])
  self.stats=dict(parsed=0,eligible=0,invalid=0,continuity_blocks=0,deployments=0)
 def observe(self,packet,link,pid,now):
  try:
   from runtime.core.fast_packet import parse_packet_fast
   p=parse_packet_fast(packet if type(packet) is bytes else bytes(packet),int(link))
   if p.proto!=17 or p.fragmented or p.udp_payload is None:return
   parts=frames(p.udp_payload)
   if parts is None:return
   key=hashlib.blake2b(repr((p.src_ip,p.dst_ip,p.sport,p.dport)).encode(),digest_size=16).hexdigest()
   s=self.flows.get(key)
   if s is None or now-s['last']>30:
    s=dict(first=now,last=now,n=0,total=0,good=0,duplicates=0,cc={},pmt=set(),es=set(),pat=0,pmts=0,pes=0,blocked=-1.)
    self.flows[key]=s
   self.flows.move_to_end(key);s['last']=now;s['n']+=1;valid=True;continuity=True
   for tid,cc,start,payload,disc,data,digest in parts:
    if tid==8191:continue
    if tid not in s['cc'] and len(s['cc'])>=64:valid=False;break
    old=s['cc'].get(tid)
    if payload and old is not None and not disc:
     s['total']+=1
     if cc==(old[0]+1)%16:s['good']+=1
     elif cc==old[0] and digest==old[1]:s['duplicates']+=1
     else:continuity=False
    s['cc'][tid]=(cc,digest)
    if tid==0 and start:
     sec=section(data,0)
     if sec is None or (len(sec)-12)%4:valid=False;continue
     pmts=set()
     for k in range(8,len(sec)-4,4):
      if int.from_bytes(sec[k:k+2],'big'):pmts.add(((sec[k+2]&31)<<8)|sec[k+3])
     if not pmts or len(pmts)>16:valid=False;continue
     if pmts!=s['pmt']:s['es']=set();s['pmts']=0
     s['pmt']=pmts;s['pat']+=1
    elif tid in s['pmt'] and start:
     sec=section(data,2)
     if sec is None or len(sec)<16:valid=False;continue
     k=12+(((sec[10]&15)<<8)|sec[11]);streams=set()
     while k+5<=len(sec)-4:
      streams.add(((sec[k+1]&31)<<8)|sec[k+2]);k+=5+(((sec[k+3]&15)<<8)|sec[k+4])
     if k!=len(sec)-4 or not streams or len(streams)>32:valid=False;continue
     s['es']=streams;s['pmts']+=1
    elif tid in s['es']:
     if start:
      if not data.startswith(b'\0\0\1') or len(data)<9:valid=False
      else:s['pes']+=1
    elif tid==17:
     if start and section(data,0x42) is None:valid=False
    else:valid=False
   if not continuity:s['blocked']=now+30.;self.stats['continuity_blocks']+=1
   if not valid:self.stats['invalid']+=1
   self.records[pid]=dict(flow=key,state=s,valid=valid and continuity,time=now)
   self.stats['parsed']+=1
   while len(self.records)>4000:self.records.popitem(last=False)
   while len(self.flows)>128:self.flows.popitem(last=False)
  except (dpkt.Error,ValueError,IndexError,AttributeError,TypeError):return
 def eligible(self,row,now,envelope):
  s=row['state'];return bool(row['valid'] and envelope.permits(now) and now-s['first']>=2 and s['n']>=128 and s['pat']>=2 and s['pmts']>=2 and s['pes']>=32 and s['blocked']<now and s['good']/max(1,s['total'])>=.995)
 def _collect_members(self,ids,now,envelope,hard,enabled):
  members={}
  if enabled:
   for j,pid in enumerate(ids):
    r=self.records.get(pid)
    if r and not hard[j] and self.eligible(r,now,envelope):members.setdefault(r['flow'],[]).append(j)
  return members

 def eligible_active_refs(self,ids,now,envelope,hard,enabled):
  members=self._collect_members(ids,now,envelope,hard,enabled)
  self._cached_collect=(tuple(ids),float(now),bool(enabled),members)
  return collect_active_refs(self.refs,members)

 def step(self,source,raw,ids,now,envelope,hard,enabled,skip_scoring_mask=None):
  self.window+=1;n=len(ids);used=np.zeros(n,bool);score=np.full(n,np.inf);generation=np.zeros(n,int);deploy=[];reject={}
  cached=getattr(self,'_cached_collect',None)
  self._cached_collect=None
  if cached is not None and cached[0]==tuple(ids) and cached[1]==float(now) and cached[2]==bool(enabled):
   members=cached[3]
  else:
   members=self._collect_members(ids,now,envelope,hard,enabled)
  self.stats['eligible']+=sum(map(len,members.values()))
  active_members={}
  for key,ix in members.items():
   g=self.refs.get(key)
   if g is not None:self.refs.move_to_end(key)
   needs_collect=(g is None) or (g['active'] is None) or (self.window-g['last_fit']>=26)
   if not needs_collect and skip_scoring_mask is not None:
    kept=[j for j in ix if not skip_scoring_mask[j]]
    if kept:active_members[key]=kept
   else:
    active_members[key]=ix
  if active_members:
   need=np.unique(np.concatenate([np.asarray(v,int) for v in active_members.values()]))
   xs,mus,recs=source.embedding(raw[need])
   pos={int(gidx):i for i,gidx in enumerate(need)}
   p=self.fitter.policy
   for key,ix in active_members.items():
    ix=np.asarray(ix,int);loc=np.asarray([pos[int(j)] for j in ix],int);g=self.refs.setdefault(key,dict(blocks=deque(maxlen=6),active=None,anchor_state=None,anchor_cuts=None,generation=0,last_fit=-100));self.refs.move_to_end(key)
    old=g['active'];local=np.full(len(ix),np.inf)
    if old is not None:
     local=(self.fitter.channels(old,xs[loc],mus[loc],recs[loc])/old['cuts']).max(1)
     anchor=g.get('anchor_state')
     if anchor is not None and anchor is not old:
      anchor_local=(self.fitter.channels(anchor,xs[loc],mus[loc],recs[loc])/anchor['cuts']).max(1)
      local=np.minimum(local,anchor_local)
     score[ix]=local;used[ix]=True;generation[ix]=g['generation']
    q=ix if old is None else ix[local<=1.]
    if len(q)>128:q=q[np.linspace(0,len(q)-1,128,dtype=int)]
    if len(q)<16:continue
    qloc=np.asarray([pos[int(j)] for j in q],int)
    g['blocks'].append((xs[qloc].copy(),mus[qloc].copy(),recs[qloc].copy(),np.asarray([str(pid) for pid in np.asarray(ids)[q]]),np.asarray([key]*len(q)),self.window))
    if len(g['blocks'])==6 and self.window-g['last_fit']>=32:
     state,why=self.fitter.fit(list(g['blocks']));g['last_fit']=self.window
     if state:
      if old is None:
       g['anchor_cuts']=state['cuts'].copy()
       g['anchor_state']=state
      else:state['cuts']=apply_anti_ratchet_cuts(state['cuts'],old['cuts'],g.get('anchor_cuts'),p)
      state['available_after_window']=self.window;g['active']=state;g['generation']+=1;deploy.append(dict(flow=key,fit=state['fit_windows'],calibration=state['calibration_windows'],validation=state['validation_windows'],cuts=state['cuts'].tolist()))
      self.stats['deployments']+=1
     else:
      reject[key]=why
      # A rejected candidate was never deployed: retry with newer disjoint
      # windows after four windows; accepted reference refresh stays >=32.
      g['last_fit']=self.window-28
  while len(self.refs)>16:self.refs.popitem(last=False)
  return used,score,generation,dict(window=self.window,eligible=sum(map(len,members.values())),used=int(used.sum()),deploy_for_next_window=deploy,rejections=reject,stats=dict(self.stats),labels_used=False,scope='flow-specific protocol-qualified pseudo-reference, not benign truth')
 def finish_input(self):self.records.clear();self.flows.clear()
