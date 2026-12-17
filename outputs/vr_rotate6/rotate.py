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
def stats(z):
    return torch.cat([z.mean(-1),z.std(-1),*(v.mean(-1) for v in z.chunk(4,-1))],1).flatten(1).numpy()
def read(f):
    return torch.load(f,map_location='cpu',weights_only=True)
"""Frozen feature audit. All inputs private, output aggregates only."""
from pathlib import Path
import numpy as np
import json, time
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

D=Path('/root/vr_fullband_resume_42522')
P=D/'work/vr_stop6'
O=D/'outputs/vr_stop6'
data=np.load(D/'acc_eval_private.npz')
u,w,r,x=[data[k] for k in ('u','w','r','acc192')]
assert len(set(zip(u,w,r)))==len(u)==3199 and set(r)==set(range(8))
import sys
test=True
mask=(r<5)|test
u,w,r,x=[v[mask] for v in (u,w,r,x)]
fit=r<3
cal=(r>=3)&(r<5)
q=r>=5
assert q.sum()==1200*test
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
from torch.nn import functional as F
torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32=False
out=Path(__file__).parent
T=torch.from_numpy(data['spectrogram']).cuda()

def embed(z):
    return torch.cat([z.mean(-1),z.std(-1),*(i.mean(-1) for i in z.chunk(4,-1))],1).flatten(1)
def report(s):
    cut=np.quantile(s[cal&known&~who],.95,method='higher')
    pos=q&who; n=q&~known
    assert pos.sum()==120 and n.sum()==360
    return [int((s[pos]<=cut).sum()),int((s[n]>cut).sum()),round(float(roc_auc_score(who[pos|n],s[pos|n])),6)]
def norm(s):
    a=s[cal&known&~who]
    return (s-a.mean())/a.std()
results={}
for owner in range(1,7):
    who=u==owner
    def personal(v):
        p=unit(np.stack([v[fit&who&(w==k)].mean(0) for k in range(40)]))
        return (v*p[w]).sum(1)
    b=personal(unit(x))
    others=np.random.default_rng(2026+owner).permutation(np.unique(u[~who]))

    for fold,held in enumerate(others.reshape(3,3)):
        known=~np.isin(u,held)
        key=str(owner)+'_'+str(fold)
        results[key]={'ACC':report(b)}
        if fold==0:cache={}
        ck=read(D/f'detail_full200/u{owner}_step1500.pt')
        if owner<=2:
            d=read(D/'clean_detail_inputs.pt')
            X,A=[d[k][owner-1,d['train']].cuda() for k in ('x','y')]
        else:
            d=read(D/f'enroll_u{owner}.pt')
            X,A=d['x'].cuda(),d['y'].cuda()
        ii=np.flatnonzero(fit&who)
        dist=torch.cdist(X.flatten(1),T[ii].flatten(1))
        ix=ii[dist.argmin(1).cpu().numpy()]
        assert len(set(ix))==len(X) and dist.min(1).values.max()<.1
        groups=[np.flatnonzero(w[ix]==j) for j in range(40)]
        negatives=[np.flatnonzero(fit&known&~who&(w==j)) for j in range(40)]
        f=GeneratorAudioToAcc(1,64,3).cuda().eval().requires_grad_(False)
        f.load_state_dict(ck['F'])
        mu=embed(A).mean(0);sd=embed(A).std(0).clamp_min(.05)
        def enc(y):return F.normalize((embed(y)-mu)/sd)
        target=enc(A)

        for mode in ['base','paired','repeat','select','matched']:
            if fold and mode in cache:
                direct,ga=cache[mode]
                results[key][mode]=[report(direct),report(ga),report(.75*norm(b)+.25*norm(ga))]
                continue
            g=Forward2D().cuda()
            g.load_state_dict(ck['G'])
            opt=torch.optim.Adam(g.parameters(),lr=1e-5)
            rng=np.random.default_rng(42)
            if mode=='matched':
                with torch.no_grad():
                    z0=embed(g(X))
                    m0=z0.mean(0);s0=z0.std(0).clamp_min(.05)
                def feat(y):return F.normalize((embed(y)-m0)/s0)
            for step in range(0 if mode=='base' else 150):
                words=rng.choice(40,6,False)
                i,j=np.array([rng.choice(groups[k],2,False) for k in words]).T
                neg=np.stack([rng.choice(negatives[k],4,False) for k in words])
                y=g(X[i])
                loss=F.l1_loss(y,A[i])+F.l1_loss(f(y),X[i])
                if mode in ['repeat','select']:
                    z=enc(y)
                    score=(z*target[j]).sum(1)
                    loss=loss+.15*(1-score).mean()
                    if mode=='select':
                        bad=enc(g(T[neg.flatten()])).reshape(6,4,-1)
                        tail=(bad*target[j,None]).sum(2).max(1).values
                        loss=loss+.3*F.relu(.2+tail-score).mean()+.2*F.relu(tail-.1).mean()
                if mode=='matched':
                    anchor=feat(g(X[j]))
                    good=(feat(y)*anchor).sum(1)
                    bad=feat(g(T[neg.flatten()])).reshape(6,4,-1)
                    high=(bad*anchor[:,None]).sum(2).max(1).values
                    loss=loss+.15*(1-good).mean()+.3*F.relu(.2+high-good).mean()+.2*F.relu(high-.1).mean()
                opt.zero_grad();loss.backward();opt.step()
            g.eval()
            with torch.no_grad():
                z=torch.cat([embed(g(v)) for v in T.split(32)])
                ref=F.normalize(torch.stack([target[ids].mean(0) for ids in groups]))
                direct=(F.normalize((z-mu)/sd)*ref[w]).sum(1).cpu().numpy()
                z=z.cpu().numpy()
                ga=personal(unit(StandardScaler().fit(z[fit&who]).transform(z)))
                if mode in ('base','paired','repeat'):cache[mode]=(direct,ga)
                results[key][mode]=[report(direct),report(ga),report(.75*norm(b)+.25*norm(ga))]
                print(key,mode,results[key][mode][-1],flush=True)
                (out/'rotate.json').write_text(json.dumps(results))
