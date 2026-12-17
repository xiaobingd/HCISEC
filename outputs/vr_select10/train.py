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
def test_model(final=False):
    g.eval();f.eval()
    mask=np.ones(len(u),bool) if final else (r<5)&known
    with torch.no_grad():
        chunks=[]
        for v in T[mask].split(32):
            y=g(v)
            chunks.append(torch.cat([embed(y),embed(f(y))],1))
        z=torch.cat(chunks).cpu().numpy()
    tr=(fit&known)[mask]
    z=StandardScaler().fit(z[tr]).transform(z)
    lr=LogisticRegression(C=.1,class_weight='balanced',max_iter=300).fit(z[tr],who[mask][tr])
    scores=np.zeros(len(u));scores[mask]=lr.decision_function(z)
    cut=np.quantile(scores[(r==3)&known&~who],.95,method='higher')
    pos=(q if final else r==4)&who
    neg=(q&~known if final else (r==4)&known&~who)
    fa=int((scores[neg]>cut).sum());fr=int((scores[pos]<=cut).sum())
    far=fa/int(neg.sum());frr=fr/int(pos.sum())
    allfa=int((scores[q&~who]>cut).sum()) if final else None
    g.train();f.train()
    return dict(allfa=allfa,fa=fa,fr=fr,far=far,frr=frr,worst=max(far,frr),hter=(far+frr)/2)
def key(v):return v['worst'],v['hter']
res={}
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
states={}
mode='pairrank'
up='resize'

seed=42
steps=[100,200,300,450,600,900,1200]
for check in [True,False]:
 for owner in range(1,11):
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
    others=np.random.default_rng(2027).permutation(np.unique(u[~who]))
    known=~np.isin(u,others[:3])
    negatives=[np.flatnonzero(fit&known&~who&(w==j)) for j in range(40)]
    if check:continue
    label=f'U{owner:02d}'
    variant='selective'
    dest=out/(label+'.json')
    if dest.exists():
        continue
    best=(2.,2.)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    g=Forward2D().cuda()
    f=GeneratorAudioToAcc(1,64,3,upsample=up).cuda()
    da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).cuda()
    dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).cuda()
    head=nn.Sequential(nn.LayerNorm(1920),nn.Linear(1920,1)).cuda()
    aux=nn.ModuleList([nn.Sequential(nn.Conv2d(4,12,5,2,2),nn.SiLU(),nn.Conv2d(12,16,3,2,1),nn.SiLU(),nn.Conv2d(16,1,1)) for _ in range(3)]).cuda()
    op=torch.optim.Adam([*g.parameters(),*f.parameters(),*head.parameters(),*aux.parameters()],lr=1e-4,betas=(.5,.999))
    dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
    rows=res[label]={}
    for step in range(1,1201):
        words=rng.choice(40,4,False)
        i,j=np.array([rng.choice(groups[k],2,False) for k in words]).T
        neg=np.stack([rng.choice(negatives[k],3,False) for k in words])
        a,b=X[i],A[i]
        ab,ba=g(a),f(b)
        dop.zero_grad()
        ld=da(ab.detach()).mean()-da(b).mean()+dx(ba.detach()).mean()-dx(a).mean()
        for disc,real,fake in ((da,b,ab),(dx,a,ba)):
            ld=ld+10*compute_gradient_penalty(disc,real,fake,a.device)
        if variant=='selective':
            # One same-word impostor per genuine. Keep the original GP.
            with torch.no_grad():
                other=g(T[neg[:,0]])
            ld=ld+.5*(da(other).mean()-da(b).mean())
        ld.backward();dop.step()
        op.zero_grad()
        rec=f(ab)
        loss=10*(F.l1_loss(ab,b)+.5*detail(ab,b)+F.l1_loss(ba,a)+F.l1_loss(rec,a)+F.l1_loss(g(ba),b))-da(ab).mean()-dx(ba).mean()
        if mode!='original':
            def logit(y,c):return head(torch.cat([embed(y),embed(c)],1)).flatten()
            y=g(torch.cat([X[j],T[neg.flatten()]]))
            cy=f(y);z=logit(y,cy)
            pos=logit(ab,rec);alt=z[:4];bad=z[4:].reshape(4,3)
            loss=loss+.5*(F.softplus(-torch.cat([pos,alt])).mean()+F.softplus(bad).mean())
            if mode=='pairrank':
                loss=loss+.5*F.softplus(2+bad.max(1).values-torch.minimum(pos,alt)).mean()+.1*F.smooth_l1_loss(pos,alt)
            if variant=='selective':
                # Critic is updated only by dop. Generator lowers outsider realism.
                logits=da(torch.cat([ab,y[4:]])).reshape(16,-1).mean(1)
                loss=loss+.5*F.relu(1+logits[4:].reshape(4,3).max(1).values-logits[:4]).mean()
        loss.backward();op.step()
        if step in steps:
            v=test_model()
            rows[str(step)]=v
            print(label,step,v,flush=True)
            if key(v)<best:
                best=key(v)
                chosen=step
                torch.save({k:model.state_dict() for k,model in zip(['g','f','da','dx','head'],[g,f,da,dx,head])},out/(label+'.pt'))
    best_state=read(out/(label+'.pt'))
    g.load_state_dict(best_state['g']);f.load_state_dict(best_state['f'])
    result=dict(owner=label,n=len(X),dev=rows,chosen=chosen,query=test_model(True))
    print("final",label,chosen,result['query'],flush=True)
    dest.with_suffix('.tmp').write_text(json.dumps(result))
    dest.with_suffix('.tmp').replace(dest)
print("complete")
