"""Two Context Q networks, hierarchical Double-DQN and configurable replay."""
import copy
from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch import nn
import para as config
from data_utils import sha256
class Encoder(nn.Module):
 def __init__(self,h=32):
  super().__init__();adj=np.zeros((64,64),np.float32)
  for u,v in config.edges:adj[u,v]=1
  self.register_buffer('outgoing',torch.tensor(adj/np.maximum(adj.sum(1,keepdims=True),1)))
  self.register_buffer('incoming',torch.tensor(adj.T/np.maximum(adj.T.sum(1,keepdims=True),1)))
  self.first=nn.Sequential(nn.Linear(52,h),nn.ReLU())
  self.message=nn.Sequential(nn.Linear(3*h,h),nn.ReLU())
 def forward(self,state):
  y=state.reshape(-1,64,52);h=self.first(y)
  h=self.message(torch.cat([h,torch.einsum('ij,bjh->bih',self.outgoing,h),torch.einsum('ij,bjh->bih',self.incoming,h)],-1))
  return y,h

# Encoder is a temporary graph-buffer builder. Its unused 32-wide allocations
# intentionally preserve the reference RNG sequence; actual Q embeddings are64.
class ContextEncoder(nn.Module):
 def __init__(self):
  super().__init__();original=Encoder()
  self.register_buffer('outgoing',original.outgoing);self.register_buffer('incoming',original.incoming)
  self.embed=nn.Sequential(nn.Linear(52,64),nn.ReLU())
 def forward(self,state):
  y=state.reshape(-1,64,52);h=self.embed(y)
  context=torch.cat([h,h.mean(1)[:,None,:].expand(-1,64,-1),torch.einsum('ij,bjh->bih',self.outgoing,h),torch.einsum('ij,bjh->bih',self.incoming,h)],-1)
  return y,context

class ContextMetricQ(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=ContextEncoder();self.metric=nn.Embedding(52,16);self.head=nn.Sequential(nn.Linear(273,64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,state):
  y,h=self.encoder(state);counts=y.sum(1);pool=torch.einsum('bnm,bnh->bmh',y,h)/counts.clamp(min=1)[:,:,None];m=self.metric.weight[None].expand(len(y),-1,-1)
  return self.head(torch.cat([pool,m,counts[:,:,None]/64.],-1)).squeeze(-1)

class ContextServiceQ(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=ContextEncoder();self.metric=nn.Embedding(52,16);self.head=nn.Sequential(nn.Linear(273,64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,state,metric):
  y,h=self.encoder(state);m=self.metric(metric)[:,None,:].expand(-1,64,-1);selected=y.gather(2,metric[:,None,None].expand(-1,64,1))
  return self.head(torch.cat([h,m,selected],-1)).squeeze(-1)

MetricQ=ContextMetricQ
ServiceQ=ContextServiceQ
config_module=config
class _BaseAgents:
 def __init__(self,gamma=config.GAMMA):
  self.gamma=gamma
  self.metric=MetricQ();self.service=ServiceQ();self.metric_target=copy.deepcopy(self.metric).eval();self.service_target=copy.deepcopy(self.service).eval()
  self.mo=torch.optim.Adam(self.metric.parameters(),lr=config.DQN_LEARNING_RATE,weight_decay=config.WEIGHT_DECAY);self.so=torch.optim.Adam(self.service.parameters(),lr=config.DQN_LEARNING_RATE,weight_decay=config.WEIGHT_DECAY)
  self.updates=0
 def choose(self,state,available,random_probability,rng):
  assert state.shape[1:]==(64,52)
  x=torch.tensor(state.reshape(len(state),3328),dtype=torch.float32);fm=available.any(1)
  with torch.no_grad():mq=self.metric(x).numpy()
  metric=masked_choice(mq,fm,random_probability,rng);safe=metric.clip(min=0)
  with torch.no_grad():sq=self.service(x,torch.tensor(safe)).numpy()
  nm=available[np.arange(len(state)),:,safe].copy();nm[metric<0]=False
  node=masked_choice(sq,nm,random_probability,rng)
  return metric,node
 def update(self,buffer,rng):
  records=[buffer[j] for j in rng.choice(len(buffer),config.batch_size,replace=False)]
  s,m,n,rm,rv,ns,na,done=zip(*records)
  states=torch.tensor(np.unpackbits(np.stack(s),axis=1),dtype=torch.float32)
  following=torch.tensor(np.unpackbits(np.stack(ns),axis=1),dtype=torch.float32)
  available=torch.tensor(np.unpackbits(np.stack(na),axis=1).reshape(-1,64,52),dtype=torch.bool)
  metrics=torch.tensor(m);nodes=torch.tensor(n);terminal=torch.tensor(done,dtype=torch.float32)
  with torch.no_grad():
   feature_mask=available.any(1);valid=feature_mask.any(1)
   # SAME greedy upper action is used for both hierarchical target calculations.
   next_metric=self.metric(following).masked_fill(~feature_mask,-1e9).argmax(1)
   upper=self.metric_target(following).gather(1,next_metric[:,None]).squeeze(1)
   node_mask=available[torch.arange(len(records)),:,next_metric]
   next_node=self.service(following,next_metric).masked_fill(~node_mask,-1e9).argmax(1)
   lower=self.service_target(following,next_metric).gather(1,next_node[:,None]).squeeze(1)
   upper=torch.where(valid,upper,0.);lower=torch.where(valid,lower,0.)
   mt=torch.tensor(rm,dtype=torch.float32)+self.gamma*(1-terminal)*upper
   st=torch.tensor(rv,dtype=torch.float32)+self.gamma*(1-terminal)*lower
   self.last_targets=(mt.detach().clone(),st.detach().clone(),next_metric.detach().clone())
  mp=self.metric(states).gather(1,metrics[:,None]).squeeze(1);sp=self.service(states,metrics).gather(1,nodes[:,None]).squeeze(1)
  ml=config.TD_HUBER_DELTA*nn.functional.smooth_l1_loss(mp,mt,beta=config.TD_HUBER_DELTA);sl=config.TD_HUBER_DELTA*nn.functional.smooth_l1_loss(sp,st,beta=config.TD_HUBER_DELTA)
  self.mo.zero_grad();ml.backward();nn.utils.clip_grad_norm_(self.metric.parameters(),config.DQN_GRAD_CLIP,error_if_nonfinite=True);self.mo.step()
  self.so.zero_grad();sl.backward();nn.utils.clip_grad_norm_(self.service.parameters(),config.DQN_GRAD_CLIP,error_if_nonfinite=True);self.so.step()
  self.updates+=1
  if self.updates%config.TARGET_UPDATE==0:self.metric_target.load_state_dict(self.metric.state_dict());self.service_target.load_state_dict(self.service.state_dict())
  return float(ml.detach()),float(sl.detach())
 def save(self,path,config,igat_path=None):
  torch.save(dict(metric=self.metric.state_dict(),service=self.service.state_dict(),metric_target=self.metric_target.state_dict(),service_target=self.service_target.state_dict(),updates=self.updates,config=config,igat_sha256=sha256(igat_path or config_module.IGAT_MODEL_PATH)),path)
def masked_choice(q,mask,random_probability,rng):
 actions=np.full(len(q),-1,int)
 for i,valid in enumerate(mask):
  ix=np.flatnonzero(valid)
  if len(ix):actions[i]=rng.choice(ix) if rng.random()<random_probability else ix[np.argmax(q[i,ix])]
 return actions
class Transition(tuple):
 def __new__(cls,values,first):
  obj=super().__new__(cls,values);obj.first=first;return obj

class InitialReplay(deque):
 def append_with_step(self,transition,step):
  self.append(Transition(transition,step==0))

class Agents(_BaseAgents):
 replay_sampling=config.REPLAY_SAMPLING
 def update(self,buffer,rng):
  quota=config.REPLAY_FIRST_STEP_QUOTA
  if quota is None:
   # Exact original M sampling: draw64 then base update reorders64.
   ix=rng.choice(len(buffer),config.batch_size,replace=False)
   return super().update([buffer[int(i)] for i in ix],rng)
  first=[i for i,t in enumerate(buffer) if getattr(t,'first',False)]
  half=int(quota)
  if len(first)>=half:
   initial=rng.choice(first,half,replace=False);excluded=set(initial.tolist());other=np.array([i for i in range(len(buffer)) if i not in excluded]);rest=rng.choice(other,config.batch_size-half,replace=False)
   return super().update([buffer[int(i)] for i in np.concatenate([initial,rest])],rng)
  return super().update(buffer,rng)
