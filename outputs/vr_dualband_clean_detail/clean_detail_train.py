import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model_drop import GeneratorAudioToAcc,DiscriminatorAudio,DiscriminatorAcc
from tools import compute_gradient_penalty
root=Path(__file__).resolve().parent
d=torch.load(root/'clean_detail_inputs.pt',map_location='cpu',weights_only=True)
x,y=d['x'].cuda(),d['y'].cuda()
fit=d['train'].numpy()
ids=np.flatnonzero(fit)
out=root/'outputs'/'vr_dualband_clean_detail'
out.mkdir(parents=True,exist_ok=True)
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
def detail(p,y):
    return .5*(F.l1_loss(p.diff(dim=-1),y.diff(dim=-1))+F.l1_loss(p.diff(dim=-2),y.diff(dim=-2)))
results={}
images={}
for arm in ('temporal','spatial','spatial_detail'):
    aud=[];cyc=[];examples=[]; sharp=[]; quiet_over=[]
    for owner in (0,1):
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        g=(Forward(True) if arm=='temporal' else Forward2D()).cuda()
        f=GeneratorAudioToAcc(1,64,3).cuda()
        da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).cuda()
        dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).cuda()
        op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
        dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
        for step in range(600):
            ix=rng.choice(ids,4,replace=False)
            a,b=x[owner,ix],y[owner,ix]
            ab,ba=g(a),f(b)
            dop.zero_grad()
            ld=da(ab.detach()).mean()-da(b).mean()+dx(ba.detach()).mean()-dx(a).mean()
            for d,real,fake in ((da,b,ab),(dx,a,ba)):
                ld=ld+10*compute_gradient_penalty(d,real,fake,a.device)
            ld.backward()
            dop.step()
            op.zero_grad()
            pair=F.l1_loss(ab,b)
            if arm=='spatial_detail':
                pair=pair+.5*detail(ab,b)
            loss=10*(pair+F.l1_loss(ba,a)+F.l1_loss(f(ab),a)+F.l1_loss(g(ba),b))-da(ab).mean()-dx(ba).mean()
            loss.backward()
            op.step()
            if (step+1)%150==0:print(arm,owner+1,step+1,float(loss.detach()),flush=True)
        g.eval();f.eval()
        ea=[];ec=[]
        with torch.inference_mode():
            for j,(a,b) in enumerate(zip(x[:,~fit],y[:,~fit])):
                p=torch.cat([g(v) for v in a.split(8)])
                q=torch.cat([f(v) for v in p.split(8)])
                ea.append((p-b).abs().flatten(1).mean(1).cpu().numpy())
                ec.append((q-a).abs().flatten(1).mean(1).cpu().numpy())
                if j==owner:
                    examples.append((p[0,0].cpu().numpy(),q[0,2].cpu().numpy()))
                    sharp.append(float(detail(p,b)))
                    cut=torch.quantile(y[owner,fit].mean(dim=2),.25)
                    quiet=(b.mean(dim=2)<=cut).unsqueeze(2).expand_as(b)
                    quiet_over.append(float((p-b).relu()[quiet].mean()))
        aud.append(ea);cyc.append(ec)
        torch.save(dict(G=g.state_dict(),F=f.state_dict()),out/f'{arm}_u{owner+1}.pt')
    def score(e):
        e=np.asarray(e)
        label=np.repeat([1,0],e.shape[-1])
        z=(e[1]-e[0]).ravel()
        fpr,tpr,_=roc_curve(label,z)
        k=np.argmin(abs(fpr+tpr-1))
        return dict(matrix=e.mean(2).tolist(),own_wins=[int((e[j,j]<e[1-j,j]).sum()) for j in range(2)],
            auc=roc_auc_score(label,z),eer=float((fpr[k]+1-tpr[k])/2))
    results[arm]=dict(audio=score(aud),acc_cycle=score(cyc),audio_detail_l1=sharp,quiet_overprediction=quiet_over)
    images[arm]=examples
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    print(arm,json.dumps(results[arm]),flush=True)
fig,ax=plt.subplots(4,4,figsize=(13,9),layout='constrained')
for i in range(2):
    for j,k in enumerate(('Measured',*images)):
        vv=(y[i,~fit][0,0].cpu().numpy(),x[i,~fit][0,2].cpu().numpy()) if j==0 else images[k][i]
        for n,v in enumerate(vv):
            u=ax[2*i+n,j]
            im=u.imshow(v,aspect='auto',origin='lower',interpolation='nearest',cmap='magma',vmin=-1,vmax=1,extent=[.09,.71,0,8000 if n==0 else 400])
            if i==0 and n==0:u.set_title(k)
            if j==0:u.set_ylabel(f'U0{i+1} '+('Audio Hz' if n==0 else 'ACC Z Hz'))
            if i==1 and n==1:u.set_xlabel('Time (s)')
fig.colorbar(im,ax=ax,label='Training-scaled log magnitude')
fig.savefig(out/'heldout_private.png',dpi=160)

