"""Experimental RTP-specific reference. Score before collecting current rows.

Header syntax follows RFC3550 section5.1; syntactic consistency is NOT benignity.
All parameters below are development policy choices, not guarantees from RFC.
"""
import struct
from collections import deque
import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from model import transform

def rtp_header(data):
 if len(data)<12 or data[0]>>6!=2:return None
 end=12+4*(data[0]&15)
 if len(data)<end:return None
 if data[0]&16:
  if len(data)<end+4:return None
  end+=4+4*struct.unpack_from('!H',data,end+2)[0]
 if len(data)<end:return None
 padding=data[-1] if data[0]&32 else 0
 if data[0]&32 and (not padding or padding>len(data)-end):return None
 if len(data)-padding<=end:return None
 seq,ts,ssrc=struct.unpack_from('!HII',data,2)
 return seq,ts,ssrc,data[1]&127

class ProtocolReference:
 def __init__(self):
  self.blocks=deque(maxlen=8);self.active=None;self.generation=0
 def channels(self,state,x,mu,rec):
  d=mu-state['center']
  return np.c_[rec,np.log1p(np.maximum(np.einsum('ij,jk,ik->i',d,state['precision'],d),0)),np.log1p(state['knn'].kneighbors(x[:,:56],return_distance=True)[0][:,0])]
 def predict(self,source,raw,mask):
  ix=np.flatnonzero(mask);result=np.full(len(raw),np.nan);used=np.zeros(len(raw),bool)
  if not len(ix):return result,used
  x=transform(np.asarray(raw,np.float32)[ix],source.bundle['normalizer'])
  with torch.inference_mode():
   t=torch.from_numpy(x);mu=source.vae.mu(source.vae.encoder(t));rec=np.log1p((source.vae.decoder(mu)-t).square().mean(1).numpy());mu=mu.numpy()
  # Prior reference only. Current block cannot lower its own score.
  if self.active is not None:
   s=(self.channels(self.active,x,mu,rec)/self.active['divisors']).max(1)
   result[ix]=s;used[ix]=True
  # At most128 rows per observed packet window; bounded disjoint fit/cal blocks.
  take=np.linspace(0,len(ix)-1,min(128,len(ix)),dtype=int)
  self.blocks.append((x[take].copy(),mu[take].copy(),rec[take].copy()))
  if self.active is None and len(self.blocks)>=4 and sum(len(b[0]) for b in self.blocks)>=400:
   train=list(self.blocks)[:-2];cal=list(self.blocks)[-2:]
   xx,mm,rr=[np.concatenate([b[j] for b in train]) for j in range(3)]
   cx,cm,cr=[np.concatenate([b[j] for b in cal]) for j in range(3)]
   if len(xx)>=200 and len(cx)>=128:
    cov=LedoitWolf().fit(mm);v,u=np.linalg.eigh(cov.covariance_);v=np.maximum(v,max(1e-6,float(v.max())*.01))
    state=dict(center=cov.location_,precision=(u/v)@u.T,knn=NearestNeighbors(n_neighbors=1,algorithm='kd_tree',n_jobs=1).fit(np.unique(xx[:,:56],axis=0)))
    state['divisors']=np.maximum(np.quantile(self.channels(state,cx,cm,cr),.99,axis=0),[1e-5,1e-3,.05])
    self.active=state;self.generation+=1
  return result,used
