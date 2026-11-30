import torch
from torch import nn
from torch.nn import functional as F

class Corrector(nn.Module):
 def __init__(self):
  super().__init__();self.window=nn.Sequential(nn.Linear(232,64),nn.GELU(),nn.Linear(64,32),nn.GELU());self.offset=nn.Sequential(nn.Linear(224,64),nn.GELU(),nn.Linear(64,192))
 def forward(self,z,a,mask):
  p=F.normalize(z.mean(1),dim=1);h=self.window(torch.cat([z,a,mask[...,None]],-1)).mean(1);v=self.offset(torch.cat([p,h],1));delta=.25*v/v.norm(dim=1,keepdim=True).clamp_min(1);corrected=F.normalize(p+delta,dim=1)
  return corrected,delta,p

def objective(corrected,delta,reference):return (1-(corrected*reference).sum(1)).mean()+.05*delta.square().sum(1).mean()
