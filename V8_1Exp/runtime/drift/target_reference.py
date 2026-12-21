"""Causal MQTT-role target references from protocol-qualified pseudo-cohorts.

No labels, filenames, endpoint identities as model features or reviewer input.
Successful MQTT exchanges are evidence, not proof of benignity. The initial
candidate deliberately tolerates source OOD; definite protocol/session risk is
still excluded. Disjoint fit/calibration/validation precede future-window use.
"""
from collections import OrderedDict,deque
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors


def apply_anti_ratchet_cuts(cuts, old_cuts, anchor_cuts, policy):
    """Bound per-refresh cut expansion and prevent self-truncation shrinkage."""
    out = np.minimum(cuts, old_cuts * policy['max_expansion'])
    floor_cuts = old_cuts * policy['min_contraction']
    if anchor_cuts is not None:
        floor_cuts = np.maximum(floor_cuts, anchor_cuts * policy['anchor_floor'])
    return np.maximum(out, floor_cuts)


def collect_active_refs(groups, members):
    """Return read-only list of (active_state, member_indices) for prior-window active refs."""
    refs = []
    for key, idx in members.items():
        g = groups.get(key)
        if g is not None and g['active'] is not None:
            refs.append((g['active'], idx))
            if g.get('anchor_state') is not None and g['anchor_state'] is not g['active']:
                refs.append((g['anchor_state'], idx))
    return refs

class TargetReference:
 def __init__(self):
  self.window=0;self.groups=OrderedDict();self.events=deque(maxlen=128);self._cached_collect=None
  self.policy=dict(blocks=6,rows_per_block=128,per_session=8,per_actor=32,
       min_fit=64,min_cal=64,min_validation=32,min_sessions=8,min_actors=3,
       max_actor_share=.4,source_alarm_mass=.5,max_messages_per_second=20.,
       quantile=1-.01/3,validation_tail=.10,refresh_windows=32,max_expansion=1.25,
       min_contraction=0.98,anchor_floor=0.95)
 def channels(self,state,x,mu,rec):
  d=mu-state['center']
  return np.c_[rec,np.log1p(np.maximum(np.einsum('ij,jk,ik->i',d,state['precision'],d),0)),
         np.log1p(state['knn'].kneighbors(x[:,:56],return_distance=True)[0][:,0])]
 def fit(self,blocks):
  train=blocks[:3];cal=blocks[3:5];val=blocks[5:]
  cat=lambda bs,j:np.concatenate([b[j] for b in bs])
  x,mu,rec=[cat(train,j) for j in range(3)];cx,cm,cr=[cat(cal,j) for j in range(3)]
  vx,vm,vr=[cat(val,j) for j in range(3)]
  if min(len(x)/self.policy['min_fit'],len(cx)/self.policy['min_cal'],len(vx)/self.policy['min_validation'])<1:return None,'too_few_disjoint_rows'
  actors=cat(blocks,4);sessions=cat(blocks,3)
  _,counts=np.unique(actors,return_counts=True)
  if len(counts)<self.policy['min_actors'] or len(np.unique(sessions))<self.policy['min_sessions'] or counts.max()/len(actors)>self.policy['max_actor_share']:return None,'insufficient_session_actor_diversity'
  lw=LedoitWolf().fit(mu);v,u=np.linalg.eigh(lw.covariance_);v=np.maximum(v,max(1e-6,float(v.max())*.01))
  state=dict(center=lw.location_,precision=(u/v)@u.T,
       knn=NearestNeighbors(n_neighbors=1,algorithm='kd_tree',n_jobs=1).fit(np.unique(x[:,:56],axis=0)))
  state['cuts']=np.maximum(np.quantile(self.channels(state,cx,cm,cr),self.policy['quantile'],axis=0,method='higher'),[1e-5,1e-3,.05])
  outside=float(((self.channels(state,vx,vm,vr)/state['cuts']).max(1)>1.).mean())
  if outside>self.policy['validation_tail']:return None,'later_window_tail_rejected'
  state.update(fit_windows=[b[5] for b in train],calibration_windows=[b[5] for b in cal],validation_windows=[b[5] for b in val],validation_tail=outside)
  return state,'passed_later_window'
 def _collect_members(self,raw,ids,inspector,now,hard,enabled=True):
  raw=np.asarray(raw,np.float32);members={};sessions={};actors={};p=self.policy
  if not enabled:return members,sessions,actors
  for j,pid in enumerate(ids):
   o=inspector.records.get(pid,{});sid=o.get('session_id');b=inspector.behavior_sessions.get(sid,{})
   if hard[j] or not raw[j,26] or not inspector.core_allowed(pid,now) or inspector.risk(sid,now):continue
   if o.get('status') not in ('mqtt_valid','tcp_control_no_payload'):continue
   if not (b.get('version') in (3,4) and b.get('connect') and b.get('accepted') and b.get('publish') and b.get('message_count',0)>=3 and b.get('client_messages',0)>=2 and b.get('server_messages',0)>=1):continue
   if b['message_count']/max(1.,now-b['first'])>p['max_messages_per_second']:continue
   if b.get('closed') and not b.get('disconnect'):continue
   if not b.get('group'):continue
   flags=(1 if raw[j,14]>0 else 0)|(2 if raw[j,15]>0 else 0)|(4 if raw[j,16]>0 else 0)|(8 if raw[j,17]>0 else 0)|(16 if raw[j,18]>0 else 0)|(32 if raw[j,19]>0 else 0)
   role=next((k for k in (38,39,40,41,42,43,44) if raw[j,k]),0)
   key=(int(b['version']),role,flags,int(raw[j,12]>0))
   members.setdefault(key,[]).append(j);sessions[j]=str(sid);actors[j]=str(b['group'])
  return members,sessions,actors

 def eligible_active_refs(self,raw,ids,inspector,now,hard,enabled=True):
  res=self._collect_members(raw,ids,inspector,now,hard,enabled)
  self._cached_collect=(tuple(ids),float(now),bool(enabled),res)
  return collect_active_refs(self.groups,res[0])

 def step(self,source,raw,ids,inspector,now,hard,source_attack,enabled=True,skip_scoring_mask=None):
  self.window+=1;n=len(raw);tau=float(source.bundle['threshold']);raw=np.asarray(raw,np.float32)
  score=np.full(n,np.inf);used=np.zeros(n,bool);generation=np.zeros(n,int);p=self.policy
  cached=getattr(self,'_cached_collect',None)
  self._cached_collect=None
  if cached is not None and cached[0]==tuple(ids) and cached[1]==float(now) and cached[2]==bool(enabled):
   members,sessions,actors=cached[3]
  else:
   members,sessions,actors=self._collect_members(raw,ids,inspector,now,hard,enabled)
  active_members={}
  for key,idx in members.items():
   g=self.groups.get(key)
   if g is not None:self.groups.move_to_end(key)
   needs_collect=(g is None) or (g['active'] is None) or (self.window-g['last_fit']>=p['refresh_windows']-p['blocks'])
   if not needs_collect and skip_scoring_mask is not None:
    kept=[j for j in idx if not skip_scoring_mask[j]]
    if kept:active_members[key]=kept
   else:
    active_members[key]=idx
  deployments=[];rejections={};details={};collected=0
  if active_members:
   # Same frozen neural object and normalizer. Only statistical references fit.
   # Embed only member indices (mathematically identical to full-window embedding, saves Decoder rows).
   need=np.unique(np.concatenate([np.asarray(v,int) for v in active_members.values()]))
   xs,mus,recs=source.embedding(raw[need])
   pos={int(gidx):i for i,gidx in enumerate(need)}
   for key,idx in active_members.items():
    idx=np.asarray(idx,int);loc=np.asarray([pos[int(j)] for j in idx],int);g=self.groups.setdefault(key,dict(blocks=deque(maxlen=p['blocks']),active=None,anchor_state=None,anchor_cuts=None,generation=0,last_fit=-100))
    self.groups.move_to_end(key);old=g['active']
    local=np.full(len(idx),np.inf)
    if old is not None:
     local=(self.channels(old,xs[loc],mus[loc],recs[loc])/old['cuts']).max(1)
     anchor=g.get('anchor_state')
     if anchor is not None and anchor is not old:
      anchor_local=(self.channels(anchor,xs[loc],mus[loc],recs[loc])/anchor['cuts']).max(1)
      local=np.minimum(local,anchor_local)
     score[idx]=local;used[idx]=True;generation[idx]=g['generation']
    # Collect only AFTER current decisions were fixed. Active outliers cannot
    # enlarge their own future acceptance envelope.
    source_known=np.asarray(source_attack)[idx]>=0
    ood=bool(source_known.any() and (np.asarray(source_attack)[idx][source_known]>0).mean()>=p['source_alarm_mass'])
    if not ood:continue
    eligible=idx if old is None else idx[local<=1.]
    taken=[];sc={};ac={}
    for j in eligible:
     sid,actor=sessions[int(j)],actors[int(j)]
     if sc.get(sid,0)>=p['per_session'] or ac.get(actor,0)>=p['per_actor']:continue
     taken.append(int(j));sc[sid]=sc.get(sid,0)+1;ac[actor]=ac.get(actor,0)+1
    if len(taken)>p['rows_per_block']:taken=[taken[k] for k in np.linspace(0,len(taken)-1,p['rows_per_block'],dtype=int)]
    if len(taken)<16:continue
    q=np.asarray(taken);qloc=np.asarray([pos[int(j)] for j in q],int);collected+=len(q)
    g['blocks'].append((xs[qloc].copy(),mus[qloc].copy(),recs[qloc].copy(),np.asarray([sessions[j] for j in taken]),np.asarray([actors[j] for j in taken]),self.window))
    if len(g['blocks'])==p['blocks'] and self.window-g['last_fit']>=p['refresh_windows']:
     state,why=self.fit(list(g['blocks']));g['last_fit']=self.window
     if state is not None:
      if old is None:
       g['anchor_cuts']=state['cuts'].copy()
       g['anchor_state']=state
      else:state['cuts']=apply_anti_ratchet_cuts(state['cuts'],old['cuts'],g.get('anchor_cuts'),p)
      state['available_after_window']=self.window
      g['active']=state;g['generation']+=1;deployments.append(str(key))
     else:rejections[str(key)]=why
    a=g['active']
    details[str(key)]=dict(generation=g['generation'],fit_windows=a['fit_windows'] if a else [],calibration_windows=a['calibration_windows'] if a else [],validation_windows=a['validation_windows'] if a else [],cuts=a['cuts'].tolist() if a else None,available_after_window=a['available_after_window'] if a else None)
  while len(self.groups)>64:self.groups.popitem(last=False)
  diag=dict(window=self.window,eligible_packets=sum(map(len,members.values())),used_packets=int(used.sum()),collected_rows=collected,deployments_for_next_window=deployments,rejections=rejections,cohorts=details,pseudo_benign_only=True,labels_used=False,source_score_gate_bypassed_only_with_protocol_evidence=True)
  self.events.append(diag)
  return used,score,generation,diag
