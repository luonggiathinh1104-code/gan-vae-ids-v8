"""Bounded observed ARP/DNS exchanges. No address whitelist or true labels."""
from collections import OrderedDict
import dpkt,hashlib

class LinkContext:
 def __init__(self):
  self.arp=OrderedDict();self.bindings=OrderedDict();self.dns=OrderedDict();self.max_entries=2048
 def trim(self):
  for store in [self.arp,self.bindings,self.dns]:
   while len(store)>self.max_entries:store.popitem(last=False)
 def binding(self,ip,mac,now):
  row=self.bindings.get(ip)
  if row is None or now-row['last']>300:
   row=dict(mac=mac,last=now,pairs=0,blocked=-1);self.bindings[ip]=row
  elif row['mac']!=mac:
   row['blocked']=now+60;row['pairs']=0
  row['last']=now;self.bindings.move_to_end(ip)
  return row
 def observe(self,packet,link,pid,now):
  from runtime.core.fast_packet import parse_packet_fast
  p=parse_packet_fast(packet if type(packet) is bytes else bytes(packet),int(link))
  if p.ethertype!=0x0806 and not (p.proto==17 and (p.sport==53 or p.dport==53)):
   return {}
  eth=dpkt.sll.SLL(packet) if link==113 else dpkt.ethernet.Ethernet(packet);ip=eth.data;result={}
  if isinstance(ip,dpkt.arp.ARP):
   a=ip
   if a.hrd!=1 or a.pro!=dpkt.ethernet.ETH_TYPE_IP or a.hln!=6 or a.pln!=4 or a.op not in (1,2):return result
   if not any(a.spa) or a.sha[0]&1 or not any(a.sha):return result
   if link==1 and bytes(a.sha)!=bytes(eth.src):return result
   if a.op==1:
    self.arp[(bytes(a.spa),bytes(a.tpa),bytes(a.sha))]=(now,pid)
   else:
    key=(bytes(a.tpa),bytes(a.spa),bytes(a.tha));q=self.arp.pop(key,None)
    if q is not None and 0<=now-q[0]<=5:
     left=self.binding(bytes(a.spa),bytes(a.sha),now);right=self.binding(bytes(a.tpa),bytes(a.tha),now)
     if left['blocked']<now and right['blocked']<now:
      left['pairs']+=1;right['pairs']+=1
      # Several observed request/reply exchanges, not one unsolicited reply.
      if min(left['pairs'],right['pairs'])>=3:result=dict(link_type=104,link_context_ok=True,matched_request_packet=q[1])
   self.trim();return result
  t=getattr(ip,'data',None)
  if not isinstance(t,dpkt.udp.UDP) or 53 not in (t.sport,t.dport) or len(t.data)>4096:return result
  try:d=dpkt.dns.DNS(bytes(t.data))
  except (dpkt.Error,ValueError,UnicodeError,IndexError):return result
  if d.opcode or d.tc or len(d.qd)!=1:return result
  q=d.qd[0]
  if not q.name or len(q.name)>253 or q.cls!=1 or q.type not in (1,12,16,28,33):return result
  question=(q.name.lower(),q.type,q.cls)
  if not d.qr and t.dport==53:
   key=(bytes(ip.src),bytes(ip.dst),t.sport,t.dport,d.id,question);self.dns[key]=now
  elif d.qr and t.sport==53 and d.rcode in (0,3) and len(d.an)<=32:
   key=(bytes(ip.dst),bytes(ip.src),t.dport,t.sport,d.id,question);sent=self.dns.pop(key,None)
   if sent is not None and 0<=now-sent<=5:result=dict(link_type=105,link_context_ok=True)
  self.trim();return result
