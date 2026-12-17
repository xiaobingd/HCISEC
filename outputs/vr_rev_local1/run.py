from pathlib import Path
import sys,time,torch,numpy as np
from torch import nn
D=Path('D:/Codex/HCISEC')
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

D=Path('D:/Codex/HCISEC')
P=D/'work/vr_stop6'
O=D/'outputs/vr_stop6'
data=np.load(D/'work/vr_temporal600_auth_ten/acc_eval_private.npz')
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
first=np.array([[np.flatnonzero(fit&(u==i)&(w==j))[np.argmin(r[fit&(u==i)&(w==j)])] for j in range(40)] for i in range(1,11)])
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def white(z):
    cells=z[first]
    a=(cells-cells.mean(1,keepdims=True)).reshape(400,-1)
    _,s,v=np.linalg.svd(a,full_matrices=False)
    corr=(1/np.sqrt(1+s*s/(np.sum(s*s)/z.shape[1]))-1)[:,None]*v
    return unit(z+(z@v.T)@corr)
def margin(z,train):
    p=np.array([unit(np.stack([z[train&(w==j)&(u==i)].mean(0) for i in range(1,11)])) for j in range(40)])
    scores=np.einsum('nd,nkd->nk',z,p[w])
    return scores[:,owner-1]-np.delete(scores,owner-1,axis=1).max(1)
def lr(z):
    m=LogisticRegression(C=1,class_weight='balanced',max_iter=500)
    return m.fit(z[fit],who[fit]).decision_function(z)
def scale(z):
    a=z[cal&~who]
    return (z-a.mean())/max(a.std(),1e-8)
def metrics(s,ref):
    assert np.isfinite(s).all()
    cut=np.nextafter(np.quantile(s[cal&~who],.95,method='higher'),np.inf)
    fa=(s>=cut)&q&~who
    fr=(s<cut)&q&who
    far=fa.sum()/(q&~who).sum()
    frr=fr.sum()/(q&who).sum()
    f,t,_=roc_curve(who[q],s[q],drop_intermediate=False)
    ef,et,_=roc_curve(who[q],s[q])
    j=np.argmin(abs(ef+et-1))
    hard=q&~who&(ref>np.quantile(ref[cal&~who],.95,method='higher'))
    return dict(eer=float((ef[j]+1-et[j])/2),auc=float(roc_auc_score(who[q],s[q])),
        far=float(far),frr=float(frr),hter=float((far+frr)/2),far5=float(f[t>=.95-1e-10].min()),
        hard_auc=float(roc_auc_score(who[hard|(q&who)],s[hard|(q&who)])),
        fa=int(fa.sum()),fr=int(fr.sum()),fixed_fa=int((hard&~fa).sum()),new_fa=int((~hard&fa).sum()))


import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
O=D/'outputs/vr_stop6'
cal=r==4
train=r==3
t=torch.from_numpy(data['spectrogram'][mask])
raw=torch.cat([t.mean(-1),t.std(-1),*(v.mean(-1) for v in t.chunk(4,-1))],1).flatten(1).numpy()

class Fusion(nn.Module):
    def __init__(self,channels,n):
        super().__init__()
        self.filters=nn.ModuleList([nn.Sequential(nn.Conv2d(c,6,5,stride=4,padding=2),nn.SiLU(),
            nn.Conv2d(6,4,3,stride=2,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten()) for c in channels])
        self.head=nn.Sequential(nn.Linear(n+16*len(channels),12),nn.SiLU(),nn.Linear(12,1))
    def forward(self,s,views):
        z=[s[:,None].expand(-1,3,-1)]
        for net,v in zip(self.filters,views):
            z.append(net(v.flatten(0,1).contiguous(memory_format=torch.channels_last)).reshape(len(s),3,-1))
        return 2*s[:,0,None]+self.head(torch.cat(z,-1)).squeeze(-1)

def run(keys,seed,extra=None,stable=False,hard=True):
    torch.manual_seed(seed)
    a=np.stack([scores[k] for k in ['ACC']+keys],1)
    a=torch.tensor(StandardScaler().fit(a[train]).transform(a),dtype=torch.float32)
    views=[inputs[k] for k in keys]
    if extra is not None:views.append(t)
    model=Fusion([v.size(1) for v in views],a.size(1))
    def patches(ids):
        return [(v[ids,None]-(extra[w[ids]] if j==3 else v[registered[w[ids]]])).abs() for j,v in enumerate(views)]
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.01)
    ix=np.flatnonzero(train)
    pos=np.flatnonzero(who[ix])
    neg=np.array([np.flatnonzero((w[ix]==w[ix[i]])&~who[ix]) for i in pos])
    assert neg.shape==(40,9)
    rng=np.random.default_rng(seed)
    positions,others=pos,neg
    for step in range(60):
        subset=rng.choice(40,8,replace=False)
        ids=ix[np.column_stack((positions[subset],others[subset])).flatten()]
        pos=np.arange(0,80,10)
        neg=pos[:,None]+np.arange(1,10)
        z=model(a[ids],patches(ids))
        s=z.mean(1)
        loss=F.softplus(-s[pos]).mean()+F.softplus(s[neg]).mean()
        if hard:
            top=s[neg].topk(2,1).values
            base=a[ids,0]*2
            gap=(base[pos,None]-base[neg].topk(2,1).values).clamp(0,2)
            loss=loss+.4*F.softplus(.2+gap+top-s[pos,None]).mean()+.1*z[pos].var(1).mean()
        if stable:
            # Penalize dependence of the local features on which enrollment repeat was used.
            reps=patches(ids[pos])
            for net,v in zip(model.filters,reps):
                h=net(v.flatten(0,1)).reshape(8,3,-1)
                loss=loss+.2*(1-F.cosine_similarity(h,h.roll(1,1),dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return np.concatenate([model(a[i:i+128],patches(np.arange(len(u))[i:i+128])).mean(1).numpy() for i in range(0,len(u),128)])


def view(owner,step):
    path=D/f'checkpoints/vr_stop6/u{owner}_step{step}.pt'
    for _ in range(600):
        if path.exists() and path.stat().st_size>33500000:break
        time.sleep(3)
    ck=read(path)
    assert ck['step']==step
    if step in (600,6000):
        folder='vr_local2d' if step==600 else 'vr_feature_probe'
        old=read(D/f'checkpoints/{folder}/spatial_detail_u{owner}.pt')
        same=all(torch.equal(val,old[k][name]) for k in ('G','F') for name,val in ck[k].items())
        print('reuse',owner,step,same,flush=True)
        if same:
            cache='vr_local2d' if step==600 else 'vr_local2d_full6'
            return read(W/cache/f'view{owner}.pt')[mask].float()
    g=Forward2D().eval()
    f=GeneratorAudioToAcc(1,64,3).eval()
    for net,k in [(g,'G'),(f,'F')]:
        net.load_state_dict(ck[k])
        net.to(memory_format=torch.channels_last)
    parts=[]
    torch.set_num_threads(4)
    with torch.no_grad():
        for batch in t.contiguous(memory_format=torch.channels_last).split(16):
            y=g(batch)
            parts.append(torch.cat([y,f(y)],1).half())
    torch.set_num_threads(2)
    return torch.cat(parts).float()

def dev(s):
    f,tpr,_=roc_curve(who[cal],s[cal],drop_intermediate=False)
    i=np.argmin(abs(f+tpr-1))
    return dict(eer=float((f[i]+1-tpr[i])/2),far5=float(f[tpr>=.95].min()),auc=float(roc_auc_score(who[cal],s[cal])))

dest=D/'outputs/vr_rev_local1/summary.json'
results=json.loads(dest.read_text()) if dest.exists() else {}
steps=[1500]
with threadpool_limits(2):
    wx=white(x)
    for owner in range(1,2):
      who=u==owner
      rows=results.setdefault(f'U{owner:02}',{})
      for step in steps:
        if str(step) in rows:continue
        cache=D/'work/vr_rev_local1/view.pt'
        if not cache.exists():torch.save(view(owner,step).half(),cache)
        d=read(cache).float()
        scores={'ACC':margin(wx,fit)}
        inputs={'raw':t,'GA':d[:,:1],'CA':d[:,1:]}
        registered=[]
        for j in range(40):
            ids=np.flatnonzero(fit&who&(w==j))
            assert len(ids)>=2
            registered.append(np.resize(ids,3))
        registered=np.array(registered)
        for k,z in inputs.items():
            v=torch.cat([z.mean(-1),z.std(-1),*(a.mean(-1) for a in z.chunk(4,-1))],1).flatten(1).numpy()
            scores[k]=margin(white(unit(StandardScaler().fit(v[fit&who]).transform(v))),fit)
        base=scores['ACC']

        data1=read(W/'vr_dualband_clean_detail/clean_detail_inputs.pt')
        ref=data1['x'][0,data1['train']]
        audio=data1['y'][0,data1['train']]
        ix=np.flatnonzero(fit&who)
        dist=torch.cdist(ref.flatten(1),t[ix].flatten(1))
        matched=ix[dist.argmin(1).numpy()]
        assert len(set(matched))==len(ref) and dist.min(1).values.max()<.1
        f=GeneratorAudioToAcc(1,64,3).eval()
        f.load_state_dict(read(D/'checkpoints/vr_stop6/u1_step1500.pt')['F'])
        with torch.no_grad():
            synth=torch.cat([f(b) for b in audio.split(12)])
        indices=np.array([np.resize(np.flatnonzero(w[matched]==j),3) for j in range(40)])
        assert all((w[matched]==j).sum()>=2 for j in range(40))
        real=t[matched][indices]
        fake=synth[indices]
        print('matched',len(ref),flush=True)
        for method,extra,stable in [('baseline',None,False),('stable',None,True),('duplicate',real,False),('reverse',fake,False),('duplicate_stable',real,True),('reverse_stable',fake,True)]:
            preds=[]
            for seed in (42,43,44):
                v=run(['raw','GA','CA'],seed,extra=extra,stable=stable).astype(float)
                preds.append(v)
                rows[method+str(seed)]=metrics(v,base)
            rows[method]=metrics(np.mean(preds,0),base)
            dest.write_text(json.dumps(results,indent=2))
            print(method,rows[method],flush=True)
        dest.write_text(json.dumps(results,indent=2))
