import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/audio_phonetic_cross_content_20261127'))
from common import Student
from model import Complement
torch.set_num_threads(2);torch.manual_seed(42);model=Complement(Student());model.train()
x=torch.randn(8,147,146);valid=torch.ones(8,146,dtype=torch.bool);before={k:v.clone() for k,v in model.base.state_dict().items()}
z,logits,h,route,zb,za=model(x,valid);loss=(z@z.T-torch.eye(8)).square().mean();loss.backward()
assert model.router.weight.grad is not None and model.router.weight.grad.norm()>0
assert all(p.grad is None for p in model.base.parameters()) and not model.base.training
assert all(torch.equal(v,before[k]) for k,v in model.base.state_dict().items())
model.update_centers(h.detach(),route.detach(),torch.arange(8)%2)
assert torch.isfinite(model.centers).all()
zero=model(x,valid,gamma=0)[0];assert torch.allclose(zero[:,:192],zb,atol=1e-6) and torch.equal(zero[:,192:],torch.zeros_like(zero[:,192:]))
print('PASS:identitygradienttorouter,frozenbaseunchanged,EMAfinite,gamma0exactbaseline')
