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
# For each personal map, evaluate registration-only pseudoqueries of every user.
frozen={}
for k in ids:
    g,f=models(k)
    with torch.no_grad():
        for target,(X,A,ix,groups) in data10.items():
            if k==target:continue
            y=g(X)
            v=proj(representation(y,f(y)))
            frozen[k,target]=v
seed=42
up='resize'
mode='pairrank'
variant='selective'
save=out/'p4hardema01'
source=out/'p4cos01'
while not (source/'U01_P4_1800.pt').exists():time.sleep(5)
save.mkdir(exist_ok=True)
torch.backends.cudnn.benchmark=False
for owner in [1]:
    label=f'U{owner:02d}'
    who=u==owner
    bg=cal&~who
    X,A,ix,groups=data10[owner]
    ww=w[ix]
    own=torch.stack([F.normalize(refs[owner][np.setdiff1d(groups[j],[i])].mean(0),dim=0) for i,j in enumerate(ww)])
    other=templates[ww][:,[k-1 for k in ids if k!=owner]]
    competitor=torch.stack([margin(frozen[k,owner],ww,own,other) for k in ids if k!=owner]).max(0).values
    others=np.random.default_rng(2027).permutation(np.unique(u[~who]))
    known=~np.isin(u,others[:3])
    negatives=[np.flatnonzero(fit&known&~who&(w==j)) for j in range(40)]
    import copy
    for arm in ['P4','hard']:
        if (save/f'{label}_{arm}_3000.pt').exists():continue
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
        
        state=read(source/'U01_P4_1200.pt')
        for k,net in [('g',g),('f',f),('da',da),('dx',dx),('head',head)]:
            net.load_state_dict(state[k])
            assert all(torch.equal(v.cpu(),state[k][n]) for n,v in net.state_dict().items())
        o,do,rs,ts,cs=torch.load(source/'fork.pt',map_location='cpu',weights_only=True)
        op.load_state_dict(o);dop.load_state_dict(do)
        rng.bit_generator.state=rs
        torch.set_rng_state(ts);torch.cuda.set_rng_state(cs)
        print('verified fork',op.param_groups[0]['lr'],dop.param_groups[0]['lr'],flush=True)
        eg,ef=[copy.deepcopy(net).eval().requires_grad_(False) for net in [g,f]]
        if arm=='hard':
            for net,snap in zip([g,f,da,dx,head,eg,ef],snapshot):
                net.load_state_dict(snap)
            op.load_state_dict(opts[0]);dop.load_state_dict(opts[1])
            rng.bit_generator.state=opts[2]
            torch.set_rng_state(opts[3]);torch.cuda.set_rng_state(opts[4])
            assert all(torch.equal(v,snapshot[0][k]) for k,v in g.state_dict().items())
        for step in range(1201 if arm=='P4' else 1801,3001):
            scale=.1+.45*(1+np.cos(np.pi*(step-1200)/1800))
            op.param_groups[0]['lr']=1e-4*scale
            dop.param_groups[0]['lr']=2e-4*scale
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
                    other_fake=g(T[neg[:,0]])
                ld=ld+.5*(da(other_fake).mean()-da(b).mean())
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
            v=proj(representation(ab,rec))
            m=margin(v,words,own[i],other[i])
            if arm!='control':
                loss=loss+2*F.relu(.03+competitor[i]-m).mean()
            if arm=='P4':
                vn=proj(representation(y[4:],cy[4:])).view(4,3,-1)
                bad=(vn*own[i,None,:]).sum(2).max(1).values
                loss=loss+2*F.relu(.1+bad-(v*own[i]).sum(1)).mean()
            if arm=='hard':
                if (step-1801)%100==0:
                    # Score all available same-word background registrations, never calibration/query.
                    with torch.no_grad():
                        pool=np.concatenate(negatives)
                        assert (fit[pool]&known[pool]&~who[pool]).all()
                        scores=[]
                        g.eval();f.eval()
                        for part in np.array_split(pool,24):
                            yh=g(T[part])
                            zv=proj(representation(yh,f(yh)))
                            tp=templates[w[part]]
                            scores.append(margin(zv,None,tp[:,0],tp[:,1:]))
                        g.train();f.train()
                        sc=torch.cat(scores).cpu().numpy()
                        top=np.stack([pool[w[pool]==k][np.argsort(sc[w[pool]==k])[-2:]] for k in range(40)])
                hi=top[words].reshape(-1)
                yh=g(T[hi])
                zv=proj(representation(yh,f(yh)))
                tp=templates[w[hi]]
                hm=margin(zv,None,tp[:,0],tp[:,1:]).view(4,2)
                tail=F.relu(hm+.05).mean()
                sep=F.relu(.12+hm.max(1).values-m).mean()
                loss=loss+min(1.,(step-1800)/200.)*(tail+sep)
            loss.backward();op.step()
            with torch.no_grad():
                for ema,net in [(eg,g),(ef,f)]:
                    for p,t in zip(ema.parameters(),net.parameters()):
                        p.lerp_(t,.01)
                    for p,t in zip(ema.buffers(),net.buffers()):
                        p.copy_(t)
            if step==1800:
                snapshot=copy.deepcopy([net.state_dict() for net in (g,f,da,dx,head,eg,ef)])
                opts=copy.deepcopy([op.state_dict(),dop.state_dict(),rng.bit_generator.state,torch.get_rng_state(),torch.cuda.get_rng_state()])
            if step in [1800,2400,3000]:
                assert torch.isfinite(loss)
                dst=save/f'{arm}_{step}.pt'
                torch.save({k:net.state_dict() for k,net in [('g',g),('f',f),('eg',eg),('ef',ef),('da',da),('dx',dx),('head',head)]},dst.with_suffix('.tmp'))
                dst.with_suffix('.tmp').replace(dst)
            if step%100==0:print(arm,step,float(loss),flush=True)
print('complete')