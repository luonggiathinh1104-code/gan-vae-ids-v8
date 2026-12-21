"""Source-benign resource envelope independent of suspect-stream fitting."""
import json,math
from pathlib import Path
class SourceEnvelope:
 def __init__(self,profile=None):
  self.profile=json.loads((Path(__file__).parent/'source_media_envelope.json').read_text())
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
