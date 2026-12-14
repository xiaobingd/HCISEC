from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model_drop import GeneratorAudioToAcc, DiscriminatorAudio, DiscriminatorAcc
from tools import compute_gradient_penalty

root = Path(__file__).resolve().parent
torch.set_num_threads(3)
class Forward(nn.Module):
    def __init__(self,low):
        super().__init__()
        self.low=low
        def branch(n):
            return nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
                nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d((n,80)),
                nn.Flatten(1,2),nn.Conv1d(n*16,48,3,padding=1))
        self.movement=branch(5)
        self.vibration=branch(10)
        self.merge=nn.Conv1d(96,96,1)
        self.attn=nn.MultiheadAttention(96,4,batch_first=True)
        self.norm=nn.LayerNorm(96)
        self.decoder=nn.Sequential(nn.Conv1d(96,128,5,padding=2),nn.SiLU(),
            nn.Conv1d(128,80,3,padding=1),nn.Tanh())
        t=torch.arange(80)
        self.register_buffer('local',(t[:,None]-t).abs()>4)
    def forward(self,x):
        lo,hi=x[:,:,:20],x[:,:,20:]
        if not self.low:
            lo=torch.zeros_like(lo)
        h=self.merge(torch.cat([self.movement(lo),self.vibration(hi)],1)).transpose(1,2)
        z,_=self.attn(h,h,h,attn_mask=self.local,need_weights=False)
        return self.decoder(self.norm(h+z).transpose(1,2)).unsqueeze(1)

if __name__ == '__main__':
    for owner in range(3,11):
        target=root/f'temporal_u{owner}.pt'
        if target.exists():
            continue
        data=torch.load(root/f'enroll_u{owner}.pt',map_location='cpu',weights_only=True)
        x,y=data['x'].cuda(),data['y'].cuda()
        ids=np.arange(len(x))
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        g=Forward(True).cuda()
        f=GeneratorAudioToAcc(1,64,3).cuda()
        da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).cuda()
        dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).cuda()
        op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
        dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
        for step in range(600):
            ix=rng.choice(ids,4,replace=False)
            a,b=x[ix],y[ix]
            ab,ba=g(a),f(b)
            dop.zero_grad()
            ld=da(ab.detach()).mean()-da(b).mean()+dx(ba.detach()).mean()-dx(a).mean()
            for d,real,fake in ((da,b,ab),(dx,a,ba)):
                ld=ld+10*compute_gradient_penalty(d,real,fake,a.device)
            ld.backward()
            dop.step()
            op.zero_grad()
            pair=F.l1_loss(ab,b)
            loss=10*(pair+F.l1_loss(ba,a)+F.l1_loss(f(ab),a)+F.l1_loss(g(ba),b))-da(ab).mean()-dx(ba).mean()
            loss.backward()
            op.step()
            if (step+1)%150==0:print(owner,step+1,float(loss.detach()),flush=True)

        torch.save(dict(G=g.state_dict(),F=f.state_dict()), target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)
