"""Source-benign conditional score calibration, never a session label."""
from pathlib import Path
import json
import numpy as np

def control_types(raw):
 x=np.asarray(raw);out=np.full(len(x),'',dtype='<U12');empty=x[:,12]==0
 out[empty&(x[:,18]>0)&(x[:,15]==0)&(x[:,14]==0)&(x[:,16]==0)]='ack'
 out[empty&(x[:,18]>0)&(x[:,15]>0)]='synack'
 out[empty&(x[:,14]>0)]='fin'
 out[empty&(x[:,16]>0)]='rst'
 out[(x[:,39]>0)&(x[:,35]==0)]='connack'
 return out

class ControlCalibration:
 def __init__(self):
  self.profile=json.loads((Path(__file__).parent/'control_profile.json').read_text())
  self.minimum_support_sessions=json.loads((Path(__file__).parent/'behavior_profile.json').read_text())['minimum_repeated_sessions']
 def score(self,raw,source_scores,own_risk,threshold,context_weight=None):
  kinds=control_types(raw);out=np.zeros(len(raw));allowed=np.zeros(len(raw),bool)
  weight=np.ones(len(raw)) if context_weight is None else np.clip(np.asarray(context_weight,float),1.,1.10)
  for k,p in self.profile['classes'].items():
   mask=(kinds==k)&np.asarray(own_risk,bool)
   allowed|=mask;out[mask]=np.asarray(source_scores)[mask]/p['cut']*threshold*weight[mask]
  return out,allowed
