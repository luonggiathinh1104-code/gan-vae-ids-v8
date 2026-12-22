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
  from runtime.config_loader import get_config
  self.window=0;self.groups=OrderedDict();self.events=deque(maxlen=128);self._cached_collect=None
  self.adaptive_behavior=False
  self.at_v2=False
  self.policy=dict(get_config()['drift_adaptation']['target_reference'])
 def has_active_ref(self):
  return any(g.get('active') is not None for g in self.groups.values())
 def has_full_ref(self):
  return any(g.get('active') is not None and not g['active'].get('is_bootstrap',False) for g in self.groups.values())
 def channels(self,state,x,mu,rec):
  d=mu-state['center']
  return np.c_[rec,np.log1p(np.maximum(np.einsum('ij,jk,ik->i',d,state['precision'],d),0)),
         np.log1p(state['knn'].kneighbors(x[:,:56],return_distance=True)[0][:,0])]
 def _balance_blocks_by_actor(self, blocks):
  actors_all = np.concatenate([b[4] for b in blocks])
  uniq_actors, counts = np.unique(actors_all, return_counts=True)
  if len(uniq_actors) < self.policy['min_actors']:
   return blocks
  max_share = float(self.policy['max_actor_share'])
  cap = 0
  for c in range(int(counts.max()), 0, -1):
   if c / float(np.minimum(counts, c).sum()) <= max_share:
    cap = c
    break
  if cap <= 0:
   return blocks
  over_actors = {str(a): int(cnt) for a, cnt in zip(uniq_actors, counts) if cnt > cap}
  if not over_actors:
   return blocks
  # Allocate per-actor cap evenly across each block without leaking across disjoint splits
  keep_by_block = []
  for b_idx, blk in enumerate(blocks):
   b_actors = blk[4]
   keep_mask = np.ones(len(b_actors), dtype=bool)
   keep_by_block.append(keep_mask)
  for actor_name, tot_cnt in over_actors.items():
   per_blk_idx = [np.flatnonzero(blk[4] == actor_name) for blk in blocks]
   blk_lens = [len(ix) for ix in per_blk_idx]
   alloc = [int(cap * k // tot_cnt) for k in blk_lens]
   rem = cap - sum(alloc)
   for bi in sorted(range(len(blocks)), key=lambda i: (blk_lens[i] - alloc[i]), reverse=True):
    if rem <= 0:
     break
    if alloc[bi] < blk_lens[bi]:
     alloc[bi] += 1
     rem -= 1
   for bi, ix in enumerate(per_blk_idx):
    if len(ix) > alloc[bi]:
     km = keep_by_block[bi]
     km[ix] = False
     if alloc[bi] > 0:
      sel = ix[np.linspace(0, len(ix) - 1, alloc[bi], dtype=int)]
      km[sel] = True
  out = []
  for blk, km in zip(blocks, keep_by_block):
   if km.any():
    tail = blk[6:]
    out.append((blk[0][km], blk[1][km], blk[2][km], blk[3][km], blk[4][km], blk[5], *tail))
  return out if len(out) >= 6 else blocks
 def fit(self,blocks,bootstrap=False):
  min_blks = 3 if bootstrap else 6
  if len(blocks) < min_blks:
   return None, 'too_few_disjoint_rows'
  if bootstrap:
   blocks = blocks[-3:]
   train=blocks[:1];cal=blocks[1:2];val=blocks[2:3]
   min_fit, min_cal, min_val = 16, 16, 16
  else:
   train=blocks[:3];cal=blocks[3:5];val=blocks[5:]
   min_fit, min_cal, min_val = self.policy['min_fit'], self.policy['min_cal'], self.policy['min_validation']
  cat=lambda bs,j:np.concatenate([b[j] for b in bs])
  x,mu,rec=[cat(train,j) for j in range(3)];cx,cm,cr=[cat(cal,j) for j in range(3)]
  vx,vm,vr=[cat(val,j) for j in range(3)]
  actors=cat(blocks,4);sessions=cat(blocks,3)
  hard_ratios=[float(b[6]) if len(b)>6 else 1.0 for b in blocks]
  all_clean=all(hr<=0.02 for hr in hard_ratios)
  if bootstrap and getattr(self,'at_v2',False) and all_clean:
   min_fit, min_cal, min_val = 8, 8, 8
  elif (not bootstrap) and getattr(self,'at_v2',False) and all_clean:
   min_fit, min_cal, min_val = min(min_fit, 48), min(min_cal, 32), min(min_val, 16)
  _,counts=np.unique(actors,return_counts=True)
  min_sess = min(self.policy['min_sessions'], self.policy['min_actors']) if getattr(self,'adaptive_behavior',False) else self.policy['min_sessions']
  if (not bootstrap) and getattr(self,'adaptive_behavior',False) and len(counts)>=self.policy['min_actors'] and len(np.unique(sessions))>=min_sess and counts.max()/len(actors)>self.policy['max_actor_share']:
   blocks=self._balance_blocks_by_actor(blocks)
   train=blocks[:3];cal=blocks[3:5];val=blocks[5:]
   x,mu,rec=[cat(train,j) for j in range(3)];cx,cm,cr=[cat(cal,j) for j in range(3)]
   vx,vm,vr=[cat(val,j) for j in range(3)]
   actors=cat(blocks,4);sessions=cat(blocks,3)
   hard_ratios=[float(b[6]) if len(b)>6 else 1.0 for b in blocks]
   _,counts=np.unique(actors,return_counts=True)
  if min(len(x)/min_fit,len(cx)/min_cal,len(vx)/min_val)<1:return None,'too_few_disjoint_rows'
  uniq_sess,sess_counts=np.unique(sessions,return_counts=True)
  actor_ok=(len(counts)>=self.policy['min_actors'] and counts.max()/len(actors)<=self.policy['max_actor_share'])
  sess_ok=(len(uniq_sess)>=min_sess)
  if not (actor_ok and sess_ok):
   single_gw_ok=(
       bool(getattr(self,'at_v2',False))
       and all_clean
       and len(uniq_sess)>=min(self.policy['min_sessions'],4)
       and (sess_counts.max()/len(sessions))<=self.policy['max_actor_share']
   )
   if not single_gw_ok:
    return None,'insufficient_session_actor_diversity'
  adapt_on = bool(getattr(self,'adaptive_behavior',False))
  lw=LedoitWolf().fit(mu);v,u=np.linalg.eigh(lw.covariance_)
  v=np.maximum(v,max(1e-2,float(v.max())*.05) if adapt_on else max(1e-6,float(v.max())*.01))
  state=dict(center=lw.location_,precision=(u/v)@u.T,
       knn=NearestNeighbors(n_neighbors=1,algorithm='kd_tree',n_jobs=1).fit(np.unique(x[:,:56],axis=0)))
  raw_cuts=np.quantile(self.channels(state,cx,cm,cr),self.policy['quantile'],axis=0,method='higher')
  if adapt_on:
   state['cuts']=np.maximum(raw_cuts*np.array([1.10,1.15,1.0]),[1e-5,0.50,0.25])
  else:
   state['cuts']=np.maximum(raw_cuts,[1e-5,1e-3,.05])
  outside=float(((self.channels(state,vx,vm,vr)/state['cuts']).max(1)>1.).mean())
  if outside>self.policy['validation_tail']:return None,'later_window_tail_rejected'
  state.update(fit_windows=[b[5] for b in train],calibration_windows=[b[5] for b in cal],validation_windows=[b[5] for b in val],validation_tail=outside,is_bootstrap=bool(bootstrap))
  return state,'passed_later_window'
 def _collect_members(self,raw,ids,inspector,now,hard,enabled=True):
  raw=np.asarray(raw,np.float32);members={};sessions={};actors={};p=self.policy
  if not enabled:return members,sessions,actors
  for j,pid in enumerate(ids):
   o=inspector.records.get(pid,{});sid=o.get('session_id');b=inspector.behavior_sessions.get(sid,{})
   if hard[j] or not raw[j,26] or not inspector.core_allowed(pid,now) or inspector.risk(sid,now):continue
   if o.get('status') not in ('mqtt_valid','tcp_control_no_payload'):continue
   has_handshake=bool(b.get('version') in (3,4) and b.get('connect') and b.get('accepted') and b.get('publish') and b.get('message_count',0)>=3 and b.get('client_messages',0)>=2 and b.get('server_messages',0)>=1)
   adapt_on=bool(getattr(self,'adaptive_behavior',False))
   midstream_ok=bool(adapt_on and b.get('version') in (None,3,4) and b.get('publish') and b.get('message_count',0)>=10 and b.get('client_messages',0)>=3 and b.get('server_messages',0)>=3)
   first_ts=b['first'] if b.get('first') is not None else now
   last_ts=b['last'] if b.get('last') is not None else first_ts
   active_elapsed=max(0.0,last_ts-first_ts)
   midstream_qos0_ok=bool(
       adapt_on and b.get('version') in (None,3,4)
       and not b.get('connect',False) and not b.get('syn_seen',False) and not b.get('closed',False)
       and b.get('publish',False) and b.get('message_count',0)>=3 and b.get('client_messages',0)>=3
       and active_elapsed>=2.0 and (b.get('message_count',0)/max(1.0,active_elapsed))<=p['max_messages_per_second']
       and getattr(inspector,'semantic',{}).get(sid,{}).get('wildcard_filters',0)==0
   )
   if not (has_handshake or midstream_ok or midstream_qos0_ok):continue
   if not midstream_qos0_ok and b['message_count']/max(1.,now-b['first'])>p['max_messages_per_second']:continue
   if b.get('closed') and not b.get('disconnect'):continue
   if not b.get('group'):continue
   flags=(1 if raw[j,14]>0 else 0)|(2 if raw[j,15]>0 else 0)|(4 if raw[j,16]>0 else 0)|(8 if raw[j,17]>0 else 0)|(16 if raw[j,18]>0 else 0)|(32 if raw[j,19]>0 else 0)
   role=next((k for k in (38,39,40,41,42,43,44) if raw[j,k]),0)
   key=(int(b.get('version') or 4),role,flags,int(raw[j,12]>0))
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
    collect_gate=2.0 if getattr(self,'adaptive_behavior',False) else 1.0
    eligible=idx if old is None else idx[local<=collect_gate]
    at_v2=bool(getattr(self,'at_v2',False))
    hard_ratio=float(np.asarray(hard,bool).mean()) if len(hard) else 0.0
    elig_actors={actors[int(j)] for j in eligible}
    elig_sessions={sessions[int(j)] for j in eligible}
    per_actor_cap=p['per_actor']
    min_sess_gw=min(p['min_sessions'],4)
    if at_v2 and hard_ratio<=0.02 and len(elig_sessions)>=min_sess_gw and len(elig_actors)<p['min_actors']:
     per_actor_cap=p['rows_per_block']
    taken=[];sc={};ac={}
    for j in eligible:
     sid,actor=sessions[int(j)],actors[int(j)]
     if sc.get(sid,0)>=p['per_session'] or ac.get(actor,0)>=per_actor_cap:continue
     taken.append(int(j));sc[sid]=sc.get(sid,0)+1;ac[actor]=ac.get(actor,0)+1
    if len(taken)>p['rows_per_block']:taken=[taken[k] for k in np.linspace(0,len(taken)-1,p['rows_per_block'],dtype=int)]
    min_taken=8 if (at_v2 and hard_ratio<=0.02) else 16
    if len(taken)<min_taken:continue
    q=np.asarray(taken);qloc=np.asarray([pos[int(j)] for j in q],int);collected+=len(q)
    g['blocks'].append((xs[qloc].copy(),mus[qloc].copy(),recs[qloc].copy(),np.asarray([sessions[j] for j in taken]),np.asarray([actors[j] for j in taken]),self.window,hard_ratio))
    can_bootstrap=bool(at_v2 and old is None and len(g['blocks'])>=3)
    can_upgrade_boot=bool(at_v2 and old is not None and old.get('is_bootstrap',False) and len(g['blocks'])==p['blocks'] and self.window>old.get('available_after_window',-1))
    can_full=bool(len(g['blocks'])==p['blocks'] and self.window-g['last_fit']>=p['refresh_windows'])
    if can_bootstrap or can_upgrade_boot or can_full:
     use_boot=bool(can_bootstrap and not can_full and not can_upgrade_boot)
     state,why=self.fit(list(g['blocks']),bootstrap=use_boot)
     if state is not None or not at_v2:
      if not use_boot or not at_v2:
       g['last_fit']=self.window
     if state is not None:
      if old is None:
       g['anchor_cuts']=state['cuts'].copy()
       g['anchor_state']=state
      elif can_upgrade_boot and all(hr<=0.02 for hr in [float(b[6]) if len(b)>6 else 1.0 for b in g['blocks']]):
       # Pure-window upgrade from tiny 3-block bootstrap to full 6-block anchor (still bounded by 2.0x)
       state['cuts']=np.minimum(state['cuts'],old['cuts']*2.0)
       state['cuts']=np.maximum(state['cuts'],old['cuts']*p['min_contraction'])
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
