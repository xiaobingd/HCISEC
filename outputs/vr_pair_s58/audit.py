from pathlib import Path
import sys,time,torch,numpy as np
from torch import nn
D=Path('/root/vr_fullband_resume_42522')
sys.path.insert(0,str(D))
W=D/'work'
P=W/'vr_stop6'
sys.path.insert(0,str(W/'legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAudioToAcc
torch.set_num_threads(3)
class Forward2D(nn.Module):
    def __init__(self):
        super().__init__()
        def block(ci,co):
            return nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU())
        self.lo=nn.Sequential(block(3,24),block(24,24))
        self.hi=nn.Sequential(block(3,24),block(24,24))
        self.context=nn.MultiheadAttention(24,4,batch_first=True)
        self.decode=nn.Sequential(block(49,32),block(32,24),nn.Conv2d(24,1,3,padding=1),nn.Tanh())
        t=torch.arange(80)
        self.register_buffer('mask',(t[:,None]-t).abs()>4)
        self.register_buffer('coord',torch.linspace(-1,1,80)[None,None,:,None])
    def forward(self,x):
        h=torch.cat([self.lo(x[:,:,:20]),self.hi(x[:,:,20:])],2)
        t=h.mean(2).transpose(1,2)
        c,_=self.context(t,t,t,attn_mask=self.mask,need_weights=False)
        c=c.transpose(1,2).unsqueeze(2).expand(-1,-1,h.shape[2],-1)
        return self.decode(torch.cat([h,c,self.coord.expand(len(x),1,-1,x.shape[-1])],1))
torch.set_num_threads(4)
from torch.nn import functional as F
from train_detail_full import DiscriminatorAudio,DiscriminatorAcc,compute_gradient_penalty,detail
torch.set_num_threads(2)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=False
out=Path(__file__).resolve().parent
def embed(z):
    return torch.cat([z.mean(-1),z.std(-1),*(i.mean(-1) for i in z.chunk(4,-1))],1).flatten(1)
def center(z):
    return z.mean(0),z.std(0).clamp_min(.04)
def project(v,ref):
    return F.normalize((v-ref[0])/ref[1],dim=1)
def response(y,c):
    return torch.cat([project(embed(y),refa),project(embed(c),refx)],1)*.70710678
import time
chunks=[]
for i in range(1,11):
    with np.load(out/f'private{i}.npz') as d:
        chunks.append((d['x'],np.full(len(d['x']),i),d['w'],d['r']))
x,u,w,r=map(np.concatenate,zip(*chunks))
T=torch.tensor(x,dtype=torch.float32,device='cuda')/127.5-1
W=torch.tensor(w,device='cuda')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
import json
result={}
assert len(set(zip(u,w,r)))==3199
q=r>=5
with torch.inference_mode():
    for arm in ['S2','S4','S5','S6','S7','S8']:
        rows={}
        for owner in range(1,11):
            path=(out.parent/'vr_persononly_s234' if arm in ['S2','S4'] else out)/f'{arm}_{owner}.pt'
            while not path.exists():time.sleep(5)
            state=torch.load(path,map_location='cpu',weights_only=True)
            g=Forward2D().cuda()
            f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda()
            g.load_state_dict(state['g']);f.load_state_dict(state['f'])
            g.eval();f.eval()
            lo,hi=state['bounds'].tolist()
            def error(y):return (f(y)-a).abs().mean((1,2,3))
            matrix=[]
            for batch in T[q].split(32):
                a=(2*(batch-lo)/(hi-lo)-1).clamp(-1,1)
                y=g(a)
                matrix.append(torch.stack([error(y),error(y.mul(31).round()/31),error(y.mean(-1,keepdim=True).expand_as(y))],1))
            mat=torch.cat(matrix).cpu().numpy()
            who=u[q]==owner
            assert who.sum()==120 and (~who).sum()==1080
            vals=[]
            for loss in mat.T:
                pos=loss[who].reshape(-1,1)
                neg=np.stack([loss[(~who)&(w[q]==j)] for j in w[q][who]])
                vals.append([float(pos.mean()),float(neg.mean()),float(((pos<neg)+.5*(pos==neg)).mean())])
            rows[f'U{owner:02d}']=vals
        result[arm]=rows
        print(arm,np.mean(list(rows.values()),0))
        (out/'diagnostics.json').write_text(json.dumps(result))
