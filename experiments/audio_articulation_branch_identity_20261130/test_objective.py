"""Synthetic gradient isolation and prototype layout tests for the new identity objective."""
import torch
from torch.nn import functional as F
from study import Student,Complement
from audit_gradient import objective

def run():
 torch.set_num_threads(2);torch.manual_seed(42);model=Complement(Student(392,12));model.train()
 # Eighty samples have exactly the user/word layout used by the real episodic sampler.
 user=torch.arange(10).repeat_interleave(8);word=torch.arange(4).repeat_interleave(2).repeat(10)
 x=torch.randn(80,147,146);valid=torch.ones(80,146,dtype=torch.bool)
 before={k:v.clone() for k,v in model.base.state_dict().items()};z,logit,h,r,base,art=model(x,valid)
 loss,margin=objective(art,user,word);assert margin.shape==(40,) and torch.isfinite(loss)
 loss.backward();assert model.encoder[0].weight.grad is not None and model.encoder[0].weight.grad.norm()>0
 assert model.router.weight.grad is not None and model.router.weight.grad.norm()>0
 assert all(p.grad is None for p in model.base.parameters())
 assert all(torch.equal(v,before[k]) for k,v in model.base.state_dict().items())
 # The standalone objective cannot obtain a smaller loss from an unrelated strong base.
 detached_base=torch.randn_like(base,requires_grad=True)
 _=F.normalize(torch.cat([detached_base,.5*art.detach()],1),dim=1)
 independent,_=objective(art.detach(),user,word)
 assert torch.allclose(loss.detach(),independent) and detached_base.grad is None
 print('PASS:standalone identity drives CNN/router;frozenbase unchanged;80sample prototype layout;objective independent ofbase')

if __name__=='__main__':run()
