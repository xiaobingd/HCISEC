import numpy as np
import torch
from torch.nn import functional as F

def normalized_mean(z):
 p=np.asarray(z,dtype='float64').mean(1);return p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)

def relation_scores(z,support,query):
 p=normalized_mean(z[support]);return np.asarray(z[query],dtype='float64')@p.T

def choose(scores,labels,tie,teacher=None,valid=None):
 """Shared ACC Top3; stable teacher-positive priority, then ACC fallback."""
 nq=len(labels);top=np.empty((nq,3),dtype='int64');selected=np.empty((nq,2),dtype='int64');priority=np.zeros((nq,2),dtype=bool)
 for i,u in enumerate(labels):
  candidates=tie[i][tie[i]!=u];candidates=candidates[np.argsort(-scores[i,candidates],kind='stable')][:3];top[i]=candidates
  preferred=[]
  if teacher is not None:
   dr=scores[i,u]-scores[i,candidates];da=teacher[i,u]-teacher[i,candidates]
   mask=(dr<.2)&(da>0)&valid[i,candidates]&valid[i,u]
   preferred=candidates[mask][np.argsort(-da[mask],kind='stable')].tolist()[:2]
  fill=[int(v) for v in candidates if v not in preferred]
  selected[i]=(preferred+fill)[:2];priority[i,:len(preferred)]=True
 return top,selected,priority

def prototype_hinge(z,support,query,labels,selected):
 p=F.normalize(z[support].mean(1),dim=1);s=z[query]@p.T;g=s.gather(1,labels[:,None]);n=s.gather(1,selected);h=(.2+n-g).clamp_min(0)
 return h.mean(),dict(active_fraction=float((h.detach()>0).float().mean()),genuine_mean=float(g.detach().mean()),impostor_mean=float(n.detach().mean()))
