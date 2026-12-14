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
d=torch.load(root/'dualband_inputs.pt',map_location='cpu',weights_only=True)
x,y=d['x'].cuda(),d['y'].cuda()
fit=d['train'].numpy()
ids=np.flatnonzero(fit)
out=root/'outputs'/'vr_dualband_softdtw'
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
def soft_dtw(a,b):
    # 40 frames, two-frame band, approximately +/-31 ms on a 620 ms window.
    a=F.avg_pool1d(a[:,0],2).transpose(1,2)
    b=F.avg_pool1d(b[:,0],2).transpose(1,2)
    n=a.shape[1]
    gamma=.03
    cost=torch.cdist(a,b,p=1)/a.shape[-1]
    far=1e4
    prev2=cost.new_full((len(a),n+1),far)
    prev=prev2.clone()
    prev[:,0]=0
    for diagonal in range(1,2*n+1):
        i=torch.arange(max(1,(diagonal-2+1)//2,diagonal-n),
                       min(n,(diagonal+2)//2,diagonal-1)+1,device=a.device)
        j=diagonal-i
        cur=cost.new_full((len(a),n+1),far)
        if i.numel():
            parents=torch.stack([prev[:,i-1],prev[:,i],prev2[:,i-1]])
            cur[:,i]=cost[:,i-1,j-1]+.01*(i-j).abs()-gamma*torch.logsumexp(-parents/gamma,dim=0)
        prev2,prev=prev,cur
    return prev[:,n].mean()/n
results={}
images={}
for arm in ('high_hard','dual_hard','dual_soft'):
    aud=[];cyc=[];examples=[]
    for owner in (0,1):
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        g=Forward(arm!='high_hard').cuda()
        f=GeneratorAudioToAcc(1,64,3).cuda()
        da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).cuda()
        dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).cuda()
        op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
        dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
        for step in range(150):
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
            if arm=='dual_soft':
                pair=.5*(pair+soft_dtw(ab,b))
            loss=10*(pair+F.l1_loss(ba,a)+F.l1_loss(f(ab),a)+F.l1_loss(g(ba),b))-da(ab).mean()-dx(ba).mean()
            loss.backward()
            op.step()
            if (step+1)%50==0:print(arm,owner+1,step+1,float(loss.detach()),flush=True)
        g.eval();f.eval()
        ea=[];ec=[]
        with torch.inference_mode():
            for j,(a,b) in enumerate(zip(x[:,~fit],y[:,~fit])):
                p=torch.cat([g(v) for v in a.split(8)])
                q=torch.cat([f(v) for v in p.split(8)])
                ea.append((p-b).abs().flatten(1).mean(1).cpu().numpy())
                ec.append((q-a).abs().flatten(1).mean(1).cpu().numpy())
                if j==owner: examples.append((p[0,0].cpu().numpy(),q[0,2].cpu().numpy()))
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
    results[arm]=dict(audio=score(aud),acc_cycle=score(cyc))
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
            if j==0:u.set_ylabel(f'U0{i+1} '+('Audio Hz' if n==0 else 'ACC Z (bands)'))
            if i==1 and n==1:u.set_xlabel('Time (s)')
fig.colorbar(im,ax=ax,label='Training-scaled log magnitude')
fig.savefig(out/'heldout_private.png',dpi=160)

