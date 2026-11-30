"""Matched candidate eligibility, detached stable ranks and equal-weight top-k triplets."""
import torch
from torch.nn import functional as F

def candidate_pool(users,words,eligible):
 return (users[:,None]!=users[None,:])&eligible[:,None]&eligible[None,:]

def two_stage(reference_similarity,ranking_similarity,pool,tie_order):
 hard,hmask=select_negatives(reference_similarity,pool,tie_order,k=16)
 shared=torch.zeros_like(pool);shared.scatter_(1,hard,hmask)
 chosen,keep=select_negatives(ranking_similarity,shared,tie_order,k=8)
 return hard,hmask,chosen,keep

def select_negatives(similarity,pool,tie_order,k=8):
 assert similarity.shape==pool.shape==tie_order.shape
 similarity=similarity.detach();tie_order=tie_order.long()
 shuffled=similarity.gather(1,tie_order).masked_fill(~pool.gather(1,tie_order),-torch.inf)
 order=torch.argsort(shuffled,dim=1,descending=True,stable=True)[:,:k];indices=tie_order.gather(1,order)
 count=pool.sum(1).clamp(max=k);keep=torch.arange(k,device=pool.device)[None,:]<count[:,None]
 assert torch.all(pool.gather(1,indices)|~keep)
 return indices,keep

def triplet(z,positive,negative,keep,margin=.2):
 similarity=z@z.T;ap=similarity[torch.arange(len(z),device=z.device),positive.long()];an=similarity.gather(1,negative)
 hinge=F.relu(margin+an-ap[:,None]);count=keep.sum(1);good=count>0
 if not good.any():return z.sum()*0,dict(valid_anchors=0,active_fraction=0.,genuine_mean=0.,impostor_mean=0.)
 per=(hinge*keep).sum(1)/count.clamp_min(1)
 return per[good].mean(),dict(valid_anchors=int(good.sum()),active_fraction=float(((hinge>0)&keep).sum()/keep.sum()),
  genuine_mean=float(ap[good].detach().mean()),impostor_mean=float(an[keep].detach().mean()))
