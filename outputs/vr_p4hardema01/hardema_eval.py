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

from train_detail_full import DiscriminatorAudio,DiscriminatorAcc,compute_gradient_penalty,detail
from sklearn.linear_model import LogisticRegression


def score(z):
    cells=z[first]
    a=(cells-cells.mean(1,keepdims=True)).reshape(len(ids)*40,-1)
    _,s,v=np.linalg.svd(a,full_matrices=False)
    corr=(1/np.sqrt(1+s*s/(np.sum(s*s)/z.shape[1]))-1)[:,None]*v
    z=unit(z+(z@v.T)@corr)
    p=np.array([unit(np.stack([z[fit&(w==j)&(u==i)].mean(0) for i in ids])) for j in range(40)])
    scores=np.einsum('nd,nkd->nk',z,p[w])
    k=ids.index(owner)
    return scores[:,k]-np.delete(scores,k,axis=1).max(1)
def norm(s):
    t=s[bg]
    return (s-t.mean())/max(t.std(),1e-8)
def evaluate(scores):
    cut=np.quantile(scores[bg],.95,method='higher')
    fp,tp,_=roc_curve(who[q],scores[q],drop_intermediate=False)
    eer=np.interp(0,fp+tp-1,fp)
    return [int((scores[q&~known]>cut).sum()),int((scores[q&who]<=cut).sum()),int((scores[q&~who]>cut).sum()),round(float(eer),6)]
def pool(t):
    return torch.cat([t.mean((2,3)),t.std((2,3))],1)

ids=list(range(1,11))
first=np.array([[np.flatnonzero(fit&(u==i)&(w==j))[np.argmin(r[fit&(u==i)&(w==j)])] for j in range(40)] for i in ids])


torch.backends.cudnn.deterministic=True
data10={}
for owner in ids:
    who=u==owner
    d=read(D/'clean_detail_inputs.pt')
    X,A=[d[k][owner-1,d['train']].cuda() for k in ('x','y')] if owner<=2 else [read(D/f'enroll_u{owner}.pt')[k].cuda() for k in ('x','y')]
    ii=np.flatnonzero(fit&who)
    dist=torch.cdist(X.flatten(1),T[ii].flatten(1),compute_mode="donot_use_mm_for_euclid_dist")
    ix=ii[dist.argmin(1).cpu().numpy()]
    assert len(ii)>=len(set(ix))==len(X) and dist.min(1).values.max()<.1
    groups=[np.flatnonzero(w[ix]==j) for j in range(40)]
    assert min(map(len,groups))>=2
    print("checked",owner,len(X),float(dist.min(1).values.max()),flush=True)

    data10[owner]=X,A,ix,groups
def representation(y,c):
    return torch.cat([embed(y),embed(c)],1)
real=torch.cat([representation(A,X) for X,A,_,_ in data10.values()])
mu=real.mean(0);sd=real.std(0).clamp_min(.001)
def proj(v):
    ya,xc=((v-mu)/sd).split([480,1440],1)
    return torch.cat([F.normalize(ya),F.normalize(xc)],1)*.70710678
refs={k:proj(representation(A,X)) for k,(X,A,_,_) in data10.items()}
templates=torch.stack([torch.stack([F.normalize(refs[k][v].mean(0),dim=0) for k,(_,_,_,groups) in data10.items() for v in [groups[j]]]) for j in range(40)])
def margin(v,word,own,other):
    return (v*own).sum(1)-torch.bmm(other,v[:,:,None]).squeeze(-1).max(1).values
def models(k):
    state=read(out/f'U{k:02d}.pt')
    g=Forward2D().cuda();f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda()
    g.load_state_dict(state['g']);f.load_state_dict(state['f'])
    return g.eval(),f.eval()
def stats(s,who,calmask,testmask,bal=False):
    neg=s[calmask&~who];pos=s[calmask&who]
    def criterion(t):
        a=(neg>t).mean();b=(pos<=t).mean()
        return max(a,b),a+b,a
    cut=min(np.unique(np.r_[-np.inf,neg,pos]),key=criterion) if bal else np.quantile(neg,.95,method='higher')
    fp,tp,_=roc_curve(who[testmask],s[testmask],drop_intermediate=False)
    return [int((s[testmask&~who]>cut).sum()),int((s[testmask&who]<=cut).sum()),round(float(np.interp(0,fp+tp-1,fp)),6)]
def zscore(v,m):
    return (v-v[m].mean(0))/np.maximum(v[m].std(0),1e-8)
def dual(z):
    return .75*z[:,0]+.125*(z[:,1]+z[:,2])

save=out/'p4hardema01'
owner=1;who=u==1
steps=[100,200,300,450,600,900,1200,1800,2400,3000]
d=read(D/'clean_detail_inputs.pt')
xx,aa=[d[k][0,~d['train']].cuda() for k in ('x','y')]
ids1=np.flatnonzero(who&(r>=3)&(r<=4))
dist=torch.cdist(xx.flatten(1),T[ids1].flatten(1),compute_mode='donot_use_mm_for_euclid_dist')
ix=ids1[dist.argmin(1).cpu().numpy()]
assert len(set(ix))==80 and dist.min(1).values.max()<.1
idx=ix[r[ix]==4]
a=aa[r[ix]==4]
assert len(idx)==40 and len(set(w[idx]))==40
target=templates[w[idx],0];other=templates[w[idx],1:]
@torch.no_grad()
def gaps(g,f):
    y=g(T[idx]);z=f(y)
    return margin(proj(representation(y,z)),w[idx],target,other)
ref=torch.stack([gaps(*models(k)) for k in range(2,11)])
base=score(x)
res={}
@torch.no_grad()
def assess(arm,step,prefix,final=False):
    state=read(save/f'{arm}_{step}.pt')
    g=Forward2D().cuda();f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda()
    g.load_state_dict(state[prefix+'g']);f.load_state_dict(state[prefix+'f'])
    g.eval();f.eval()
    mask=np.ones(len(u),bool) if final else r<5
    parts=[]
    for v in T[mask].split(32):
        y=g(v);parts.append((embed(y),embed(f(y))))
    def branch(v):
        z=np.zeros((len(u),v.shape[1]),dtype=np.float32)
        z[mask]=v.cpu().numpy()
        return score(unit(StandardScaler().fit(z[fit&who]).transform(z)))
    ga,ca=[branch(torch.cat(p)) for p in zip(*parts)]
    z=np.c_[base,ga,ca]
    cm=cal if final else r==3
    tm=q if final else r==4
    s=dual(zscore(z,cm&~who))
    metrics={k:stats(s,who,cm,tm,b) for k,b in [('bal',True),('p95',False)]}
    if final:
        neg=s[cm&~who];pos=s[cm&who]
        def cost(t):
            h=(neg>t).mean();k=(pos<=t).mean()
            return max(h,k),h+k,h
        cut=min(np.unique(np.r_[-np.inf,neg,pos]),key=cost)
        errors[(arm,prefix)]=((s>cut)!=who)&q
        # Diagnostic query ROC only, not a deployed threshold
        fp,tp,_=roc_curve(who[q],s[q],drop_intermediate=False)
        metrics['far_at_2fr']=float(fp[tp>=1-2/120-1e-8].min())
        return metrics
    y=g(T[idx]);cy=f(y)
    gap=gaps(g,f)
    xt,at,_,_=data10[1]
    yt=g(xt)
    metrics.update(pair=float(F.l1_loss(y,a)),detail=float(detail(y,a)),cycle=float(F.l1_loss(cy,T[idx])),train_pair=float(F.l1_loss(yt,at)),train_cycle=float(F.l1_loss(f(yt),xt)),gap=float(gap.mean()),vsmean=float((gap-ref.mean(0)).mean()),vsbest=float((gap-ref.max(0).values).mean()),wins=int((gap>ref.max(0).values).sum()),genuine=float(s[tm&who].mean()))
    return metrics

errors={}
for arm,step in [('P4',1800),('P4',2400),('P4',3000),('hard',2400),('hard',3000)]:
    path=save/f'{arm}_{step}.pt'
    while not path.exists():time.sleep(5)
    for prefix in ['', 'e']:
        name=arm+('_EMA' if prefix else '')
        dev=assess(arm,step,prefix)
        item=res.setdefault(name,{})
        item[str(step)]=dev
        print(name,step,dev,flush=True)
        if step==3000:
            item['query']=assess(arm,step,prefix,True)
            b=errors['P4',''];h=errors[arm,prefix]
            item['changed']=[int((mask&side).sum()) for mask in (b&~h,h&~b) for side in (~who,who)]
        (save/'metrics.json').write_text(json.dumps(res))
print('complete')