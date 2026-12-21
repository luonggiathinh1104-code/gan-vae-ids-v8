import json
import math
from runtime.paths import RUNTIME_DIR
"""Observed STUN/DTLS-SRTP control context; NOT cryptographic authentication.

RFC5389 framing, RFC6347 records, RFC5764 use_srtp. Unsupported fragments or
profiles stay unknown. Control messages are excluded from the RTP reference.
"""
import struct,hashlib
from collections import OrderedDict

def server_hello(body):
 if len(body)<40 or body[:2] not in [b'\xfe\xfd',b'\xfe\xff']:return None
 p=35+body[34]
 if p+5>len(body):return None
 p+=3;n=int.from_bytes(body[p:p+2],'big');p+=2
 if p+n!=len(body):return None
 end=p+n;profile=None;seen=set()
 while p+4<=end:
  typ,size=struct.unpack_from('!HH',body,p);p+=4
  if typ in seen:return None
  seen.add(typ)
  if p+size>end:return None
  v=body[p:p+size];p+=size
  if typ==14:
   if len(v)<5 or int.from_bytes(v[:2],'big')!=2 or len(v)!=5+v[4]:return None
   code=int.from_bytes(v[2:4],'big')
   if code in [1,2]:profile=(code,10 if code==1 else 4,v[4])
 return profile if p==end else None

class MediaContext:
 def __init__(self):
  self.requests=OrderedDict();self.success=False;self.directions={};self.last_control=None
 def observe(self,p,d,now):
  if len(p)>=20 and p[0]&192==0 and p[4:8]==b'\x21\x12\xa4\x42':
   typ,n=struct.unpack_from('!HH',p);attrs={};i=20
   if n%4 or n+20!=len(p):return
   while i+4<=len(p):
    k,size=struct.unpack_from('!HH',p,i);i+=4
    if i+size>len(p):return
    attrs[k]=p[i:i+size];i+=(size+3)//4*4
   if i!=len(p):return
   if typ==1:
    self.requests[p[8:20]]=now
    while len(self.requests)>32:self.requests.popitem(last=False)
   if typ==257:
    a=attrs.get(32,b'')
    if len(a) in [8,20] and a[:1]==b'\0' and (len(a),a[1]) in [(8,1),(20,2)]:self.success=True
   return
  if len(p)<13 or p[0] not in [20,21,22,23] or p[1:3] not in [b'\xfe\xfd',b'\xfe\xff']:return
  records=[];i=0
  while i+13<=len(p):
   typ=p[i];epoch=int.from_bytes(p[i+3:i+5],'big');seq=int.from_bytes(p[i+5:i+11],'big');n=int.from_bytes(p[i+11:i+13],'big')
   if len(records)>=32 or epoch not in [0,1]:
    previous=self.directions.get(d)
    if previous:previous['closed']=True
    return
   if p[i+1:i+3] not in [b'\xfe\xfd',b'\xfe\xff'] or typ not in [20,21,22,23] or i+13+n>len(p):return
   records.append((typ,epoch,seq,p[i+13:i+13+n]));i+=13+n
  if i!=len(p):return
  v=self.directions.setdefault(d,dict(profile=None,hello=False,cert=False,key=False,done=False,ccs=False,finished=False,apps=0,last_seq={},last_hs=-1,closed=False))
  for typ,epoch,seq,body in records:
   if seq<=v['last_seq'].get(epoch,-1):continue
   v['last_seq'][epoch]=seq
   if typ==21:v['closed']=True;continue
   if typ==20 and epoch==0 and body==b'\1' and v['done']:v['ccs']=True
   if typ==22 and epoch==1 and v['ccs'] and len(body)>=24:v['finished']=True
   if typ==23 and epoch==1 and v['finished'] and len(body)>=16:v['apps']+=1
   if typ!=22 or epoch!=0:continue
   j=0
   while j+12<=len(body):
    k=body[j];size=int.from_bytes(body[j+1:j+4],'big');serial=int.from_bytes(body[j+4:j+6],'big');off=int.from_bytes(body[j+6:j+9],'big');frag=int.from_bytes(body[j+9:j+12],'big')
    if off or frag!=size or j+12+frag>len(body):break
    value=body[j+12:j+12+size];j+=12+frag
    if serial<=v['last_hs']:continue
    v['last_hs']=serial
    if k==2:
     profile=server_hello(value)
     v.update(profile=profile,hello=profile is not None,cert=False,key=False,done=False,ccs=False,finished=False,apps=0,closed=False)
    if k==11 and v['hello'] and len(value)>=7:
     total=int.from_bytes(value[:3],'big');first=int.from_bytes(value[3:6],'big')
     v['cert']=total==len(value)-3 and first>0 and first<=len(value)-6 and value[6]==48
    if k==12 and v['cert'] and len(value)>=8:v['key']=True
    if k==14 and size==0 and v['key']:v['done']=True
  self.last_control=now
 def permits(self,p,d,now):
  v=self.directions.get(d)
  if not (v and self.success and len(self.requests)>=3 and v['profile'] and v['finished'] and v['apps']>=3 and not v['closed']):return False
  if len(p)<12 or p[0]>>6!=2 or 192<=p[1]<=223:return False
  end=12+4*(p[0]&15)
  if p[0]&16:
   if len(p)<end+4:return False
   end+=4+4*int.from_bytes(p[end+2:end+4],'big')
  _,tag,mki=v['profile']
  return len(p)>end+tag+mki


class SourceEnvelope:
 def __init__(self,profile=None):
  self.profile=json.loads((RUNTIME_DIR/'source_media_envelope.json').read_text())
  if profile is not None:self.profile=dict(profile)
  self.bucket=None;self.first=0.;self.packets=0;self.bytes=0;self.blocked_until=-math.inf;self.events=0
 def observe(self,now,size):
  bucket=int(now)
  if bucket!=self.bucket:self.bucket=bucket;self.first=now;self.packets=0;self.bytes=0
  self.packets+=1;self.bytes+=size
  duration=max(.1,now-self.first)
  if self.packets/duration>self.profile['packet_cap'] or self.bytes/duration>self.profile['byte_cap']:
   if now>=self.blocked_until:self.events+=1
   self.blocked_until=now+30.
 def permits(self,now):return now>=self.blocked_until
