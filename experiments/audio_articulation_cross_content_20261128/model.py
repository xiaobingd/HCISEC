"""Frozen base plus self-routed conditional residual identity readout."""
import torch
from torch import nn
from torch.nn import functional as F

class Complement(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base.eval();self.base.requires_grad_(False)
  self.encoder=nn.Sequential(nn.Conv1d(147,64,5,padding=2),nn.GroupNorm(8,64),nn.GELU(),nn.Conv1d(64,64,3,padding=2,dilation=2),nn.GELU(),nn.Conv1d(64,64,3,padding=3,dilation=3),nn.GELU())
  self.router=nn.Linear(64,5);self.shared=nn.Linear(64,64);self.classifier=nn.Linear(256,10,bias=False)
  self.register_buffer('centers',torch.zeros(5,64));self.register_buffer('center_support',torch.zeros(5))
 def train(self,mode=True):
  super().train(mode);self.base.eval();return self
 def forward(self,x,valid,gamma=.5):
  with torch.no_grad():zbase=self.base(x,valid,auxiliary=False)[0]
  h=self.encoder(x).transpose(1,2);logits=self.router(h);route=logits.softmax(-1)*valid[...,None]
  count=route.sum(1);mean=torch.einsum('btc,btd->bcd',route,h)/(count[...,None]+1e-6)
  support=(count/5).clamp(max=1);residual=(mean-self.centers.detach())*support[...,None]
  mapped=self.shared(residual)*support[...,None];zart=F.normalize(mapped.sum(1)/support.sum(1,keepdim=True).clamp_min(1e-6),dim=1)
  return F.normalize(torch.cat([zbase,gamma*zart],1),dim=1),logits,h,route,zbase,zart
 @torch.no_grad()
 def update_centers(self,h,route,user,momentum=.95):
  means=[];supports=[]
  for uid in user.unique():
   take=user==uid;count=route[take].sum((0,1));means.append(torch.einsum('btc,btd->cd',route[take],h[take])/count[:,None].clamp_min(1e-6));supports.append(count)
  target=torch.stack(means).mean(0);count=torch.stack(supports).mean(0);good=count>1e-6
  self.centers[good]=momentum*self.centers[good]+(1-momentum)*target[good];self.center_support.copy_(count)
