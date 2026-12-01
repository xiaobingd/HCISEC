import torch
from torch import nn
from torch.nn import functional as F
from context import IdentityEncoder

def grouped_huber(pred,target,valid,weighted=False):
 if not valid.any():return pred.sum()*0
 p,t=pred[valid],target[valid]
 return (.25 if weighted else .5)*F.huber_loss(p[:,:7],t[:,:7],delta=1)+(.75 if weighted else .5)*F.huber_loss(p[:,7:],t[:,7:],delta=1)

class Predictor(nn.Module):
 def __init__(self,arm):
  super().__init__();self.arm=arm
  if arm!='P2':self.backbone=IdentityEncoder(8).backbone
  self.head=nn.Sequential(nn.Linear(192 if arm=='P2' else 128,64),nn.GELU(),nn.Linear(64,39))
 def forward(self,x,valid=None):
  if self.arm!='P2':
   h=self.backbone(x);weight=valid.float();weight=weight/weight.sum(1,keepdim=True).clamp_min(1)
   mean=(h*weight[:,None]).sum(2);std=(((h-mean[:,:,None]).square()*weight[:,None]).sum(2)+1e-6).sqrt();x=torch.cat([mean,std],1)
  return self.head(x)
