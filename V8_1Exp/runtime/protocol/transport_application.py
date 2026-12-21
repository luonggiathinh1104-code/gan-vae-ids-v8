"""Bounded observed application context, never proof of benign intent.

HTTP download headers assembled in order with bounded out-of-order fragments;
TLS application-record framing is observed, not decrypted/authenticated.
"""
import re,struct,zlib,json
import xml.etree.ElementTree as ET
DOWNLOAD_TYPES={b'application/octet-stream',b'application/vnd.debian.binary-package',b'application/zip',b'application/gzip',b'application/x-gzip',b'application/x-tar'}

def unique_object(pairs):
 result={}
 for k,v in pairs:
  if k in result:raise ValueError('Ambiguous duplicate JSON member')
  result[k]=v
 return result
def recognized_udp(payload,sport,dport):
 if {sport,dport}=={67,68} and len(payload)>=240 and payload[0] in [1,2] and payload[1:3]==b'\x01\x06' and payload[236:240]==b'\x63\x82\x53\x63':
  i=240;types=[]
  while i<len(payload):
   option=payload[i];i+=1
   if option==0:continue
   if option==255:break
   if i>=len(payload):return False
   n=payload[i];i+=1
   if i+n>len(payload):return False
   if option==53:
    if n!=1:return False
    types.append(payload[i])
   i+=n
  return len(types)==1 and 1<=types[0]<=8
 if 3702 in [sport,dport] and 0<len(payload)<=16384 and b'<!DOCTYPE' not in payload.upper() and b'<!ENTITY' not in payload.upper():
  try:
   root=ET.fromstring(payload)
   if root.tag!='{http://www.w3.org/2003/05/soap-envelope}Envelope':return False
   body=root.find('{http://www.w3.org/2003/05/soap-envelope}Body')
   namespaces=['http://schemas.xmlsoap.org/ws/2005/04/discovery','http://docs.oasis-open.org/ws-dd/ns/discovery/2009/01']
   return body is not None and len(body)==1 and body[0].tag in ['{'+ns+'}'+name for ns in namespaces for name in ['Probe','ProbeMatches','Hello','Bye','Resolve','ResolveMatches']]
  except ET.ParseError:return False
 return False
def quic_long(payload):
 if len(payload)<7 or payload[0]&0xc0!=0xc0 or payload[1:5]!=b'\x00\x00\x00\x01':return False
 dcid=payload[5]
 if dcid>20 or len(payload)<=6+dcid:return False
 scid=payload[6+dcid]
 return scid<=20 and len(payload)>7+dcid+scid
def udp_kind(payload,sport,dport):
 if dtls_application(payload):return 102
 if 29810 in (sport,dport) and 4<len(payload)<=16384 and int.from_bytes(payload[:4],'big')==len(payload)-4:
  # Observed length-prefixed Omada discovery envelope. Identifiers and
  # payload values are not learned features; this is no authentication.
  try:
   value=json.loads(payload[4:],object_pairs_hook=unique_object);h=value.get('header')
   if isinstance(h,dict) and isinstance(value.get('body'),dict) and isinstance(h.get('version'),str) and type(h.get('type')) is int and type(h.get('error')) is int and h['error']==0:return 99
  except (ValueError,UnicodeDecodeError,AttributeError,RecursionError):pass
 if 1900 in (sport,dport) and 0<len(payload)<=8192 and payload.endswith(b'\r\n\r\n'):
  lines=payload[:-4].split(b'\r\n');headers={};valid=True
  for line in lines[1:]:
   if b':' not in line:valid=False;break
   k,v=line.split(b':',1);k=k.strip().lower();v=v.strip()
   if not k or k in headers:valid=False;break
   headers[k]=v
  first=lines[0]
  if valid:
   search=first==b'M-SEARCH * HTTP/1.1' and headers.get(b'man',b'').lower()==b'"ssdp:discover"' and headers.get(b'mx',b'') in (b'1',b'2',b'3',b'4',b'5') and bool(headers.get(b'st'))
   notify=first==b'NOTIFY * HTTP/1.1' and headers.get(b'nts') in (b'ssdp:alive',b'ssdp:byebye',b'ssdp:update') and bool(headers.get(b'nt')) and bool(headers.get(b'usn'))
   reply=first==b'HTTP/1.1 200 OK' and all(headers.get(k) for k in (b'st',b'usn',b'cache-control'))
   if search or notify or reply:return 100
 # Length/CRC framing from TinyTuya's 55AA implementation. This validates
 # a datagram, not the sender or encrypted content. The rate/model guards
 # remain mandatory at the caller.
 if len(payload)>=24 and payload[:4]==b'\x00\x00\x55\xaa' and payload[-4:]==b'\x00\x00\xaa\x55' and int.from_bytes(payload[12:16],'big')==len(payload)-16 and (zlib.crc32(payload[:-8])&0xffffffff)==int.from_bytes(payload[-8:-4],'big'):return 96
 # DHCPv6 direct messages (RFC8415); relay messages remain unsupported.
 if {sport,dport}=={546,547} and 4<=len(payload)<=16384 and 1<=payload[0]<=11:
  i=4;valid=True;options=0
  while i<len(payload):
   if i+4>len(payload):valid=False;break
   size=int.from_bytes(payload[i+2:i+4],'big');i+=4
   if i+size>len(payload):valid=False;break
   i+=size;options+=1
  if valid and options:return 97
 if recognized_udp(payload,sport,dport):return 90 if {sport,dport}=={67,68} else 91
 if 443 in [sport,dport] and len(payload)>=7 and (quic_long(payload) or payload[0]&0xc0==0x40):return 92
 if len(payload)>=8 and payload[0]>>6==2 and 192<=payload[1]<=223 and (int.from_bytes(payload[2:4],'big')+1)*4<=len(payload):return 93
 if len(payload)>=20 and payload[0]>>6==0 and payload[4:8]==b'\x21\x12\xa4\x42' and int.from_bytes(payload[2:4],'big')+20==len(payload):return 94
 from runtime.protocol.protocol_reference import rtp_header
 if rtp_header(payload) is not None:return 95
 return 0

def dtls_application(payload):
 """Complete DTLS1.0/1.2 record framing, not authentication/decryption."""
 if not 29<=len(payload)<=65535:return False
 at=0;app=False;records=0
 while at<len(payload):
  if at+13>len(payload) or records>=32:return False
  kind=payload[at];version=payload[at+1:at+3];size=int.from_bytes(payload[at+11:at+13],'big')
  if kind not in (20,21,22,23) or version not in (b'\xfe\xfd',b'\xfe\xff') or not 0<size<=18432 or at+13+size>len(payload):return False
  if kind==23 and int.from_bytes(payload[at+3:at+5],'big')>0 and size>=16:app=True
  at+=13+size;records+=1
 return app
class TransportApplication:
 def __init__(self):
  self.http={};self.http_download=False;self.http_bad=False;self.tls_seen=[set(),set()]
 @property
 def tls_application(self):return sum(map(len,self.tls_seen))>=2
 def observe(self,payload,direction,seq):
  if not payload:return
  direction=int(direction);seq=int(seq)&0xffffffff
  if len(payload)>=5 and payload[0]==23 and payload[1]==3 and payload[2] in [1,2,3] and 0<struct.unpack_from('!H',payload,3)[0]<=18432:
   seen=self.tls_seen[direction]
   if len(seen)<4:seen.add(seq)
  # Coalesced handshake/change-cipher records can precede application data.
  # Traverse complete records only; never scan arbitrary ciphertext for magic.
  at=0;records=0
  while at+5<=len(payload) and records<32:
   kind=payload[at];size=int.from_bytes(payload[at+3:at+5],'big')
   if kind not in (20,21,22,23) or payload[at+1]!=3 or payload[at+2] not in (1,2,3) or not 0<size<=18432 or at+5+size>len(payload):break
   if kind==23 and len(self.tls_seen[direction])<4:self.tls_seen[direction].add((seq+at)&0xffffffff)
   at+=5+size;records+=1
  start=payload.startswith((b'HTTP/1.0 ',b'HTTP/1.1 '))
  if start:
   self.http_download=False;self.http[direction]=dict(base=seq,data=b'',pending={})
  s=self.http.get(direction)
  if s is None:return
  offset=(seq-s['base'])&0xffffffff
  if offset>=8192:return
  data=bytes(payload[:8192-offset]);existing=s['data'];overlap=min(len(data),max(0,len(existing)-offset))
  if overlap and existing[offset:offset+overlap]!=data[:overlap]:self.http_bad=True;self.http.pop(direction,None);return
  if offset<=len(existing):s['data']=existing+data[overlap:]
  elif len(s['pending'])<16:s['pending'][offset]=data
  else:self.http_bad=True;self.http.pop(direction,None);return
  for at in sorted(list(s['pending'])):
   part=s['pending'][at]
   if at>len(s['data']):break
   overlap=min(len(part),len(s['data'])-at)
   if overlap and s['data'][at:at+overlap]!=part[:overlap]:self.http_bad=True;self.http.pop(direction,None);return
   s['data']+=part[overlap:];del s['pending'][at]
  h=s['data'];end=h.find(b'\r\n\r\n')
  if end<0:
   if len(h)>=8192:self.http.pop(direction,None)
   return
  lines=h[:end].split(b'\r\n');status=lines[0].split(b' ')
  try:code=int(status[1])
  except (ValueError,IndexError):self.http_bad=True;self.http.pop(direction,None);return
  types=[v.split(b':',1)[1].strip().lower().split(b';',1)[0] for v in lines[1:] if v.lower().startswith(b'content-type:')]
  self.http_download=bool(not self.http_bad and 200<=code<300 and len(types)==1 and types[0] in DOWNLOAD_TYPES)
  self.http.pop(direction,None)
