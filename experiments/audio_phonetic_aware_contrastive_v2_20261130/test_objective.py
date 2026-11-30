import numpy as np
import torch
from context import make_permutation
from objective import candidate_pool,two_stage,triplet

def run():
 torch.set_num_threads(2);rng=np.random.default_rng(42);u=torch.arange(10).repeat_interleave(8);w=torch.arange(4).repeat_interleave(2).repeat(10)
 pool=candidate_pool(u,w,torch.ones(80,dtype=torch.bool));assert torch.all(pool.sum(1)==72)
 assert (pool&(w[:,None]==w[None,:])).any() and (pool&(w[:,None]!=w[None,:])).any()
 tie=torch.tensor(np.stack([rng.permutation(80) for _ in range(80)]));ref=torch.randn(80,80,requires_grad=True)
 hard=None
 for rank in [torch.ones(80,80,requires_grad=True),torch.randn(80,80,requires_grad=True)]:
  h,hm,n,k=two_stage(ref,rank,pool,tie)
  if hard is None:hard=h
  else:assert torch.equal(hard,h)
  assert hm.sum()==1280 and k.sum()==640 and torch.all((n[:,:,None]==h[:,None,:]).any(-1))
  assert torch.all(u[n]!=u[:,None])
  if torch.all(rank==1):
   for i in range(80):
    allowed=torch.zeros(80,dtype=torch.bool);allowed[h[i]]=True
    assert torch.equal(n[i],tie[i][allowed[tie[i]]][:8])
 zleaf=torch.randn(80,192,requires_grad=True);z=torch.nn.functional.normalize(zleaf,dim=1)
 positive=torch.tensor([int(torch.nonzero((u==u[i])&(w!=w[i]),as_tuple=True)[0][0]) for i in range(80)])
 loss,_=triplet(z,positive,n,k);loss.backward();assert zleaf.grad.norm()>0 and ref.grad is None and rank.grad is None
 empty=torch.zeros_like(pool);h,hm,n,k=two_stage(ref,rank,empty,tie);zero,_=triplet(z,positive,n,k);assert zero==0
 valid=np.array([True,True,True,True,False,False]);users=np.ones(6,dtype=int);words=np.array([0,0,1,1,0,2]);p=make_permutation(users,words,42,valid)
 assert np.array_equal(p[~valid],np.flatnonzero(~valid)) and np.array_equal(valid[p],valid) and np.all(words[p][valid]!=words[valid])
 try:make_permutation(np.ones(3),np.array([0,0,1]),42)
 except ValueError:pass
 else:raise AssertionError('cannot relax impossible crossword matching')
 print('PASS:v2same/crossword negatives72;sharedfrozenTop16;secondaryTop8;ties;equalweights;empty;noAudio/rankgrad;invalidrowsfixed;infeasiblematchingstops')

if __name__=='__main__':run()
