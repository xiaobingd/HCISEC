"""Frozen feature audit. All inputs private, output aggregates only."""
from pathlib import Path
import numpy as np
import json, time
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

D=Path('D:/Codex/HCISEC')
P=D/'work/vr_local2d_full6'
O=D/'outputs/vr_local2d_full6'
data=np.load(D/'work/vr_temporal600_auth_ten/acc_eval_private.npz')
u,w,r,x=[data[k] for k in ('u','w','r','acc192')]
assert len(set(zip(u,w,r)))==len(u)==3199 and set(r)==set(range(8))
fit=r<3
cal=(r>=3)&(r<5)
q=r>=5
assert q.sum()==1200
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
O=D/'outputs/vr_local2d_full6'
cal=r==4
train=r==3
t=torch.from_numpy(data['spectrogram'])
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

def run(keys,seed,hard=True):
    torch.manual_seed(seed)
    a=np.stack([scores[k] for k in ['ACC']+keys],1)
    a=torch.tensor(StandardScaler().fit(a[train]).transform(a),dtype=torch.float32)
    views=[inputs[k] for k in keys]
    model=Fusion([v.size(1) for v in views],a.size(1))
    def patches(ids):
        return [(v[ids,None]-v[registered[w[ids]]]).abs() for v in views]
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
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return np.concatenate([model(a[i:i+128],patches(np.arange(len(u))[i:i+128])).mean(1).numpy() for i in range(0,len(u),128)])

import sys
short='--short' in sys.argv
if short:P=D/'work/vr_local2d'
users={}
with threadpool_limits(2):
    wx=white(x)
    for owner in range(1,7):
        who=u==owner
        path=P/f'view{owner}.pt'
        for attempt in range(900):
            if path.exists():break
            time.sleep(3)
        d=torch.load(path,weights_only=True,map_location='cpu').float()
        assert d.shape==(3199,4,80,80) and torch.isfinite(d).all()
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
        result={'ACC':metrics(base,base)}
        for name,keys in [('raw',['raw']),('GA',['GA']),('three',['GA','CA']),('four',['raw','GA','CA'])]:
            if short and name!='four':continue
            a=np.stack([scores[k] for k in ['ACC']+keys],1)
            y=StandardScaler().fit(a[train]).transform(a)
            lr=LogisticRegression(C=1,class_weight='balanced').fit(y[train],who[train])
            result['lr_'+name]=metrics(lr.decision_function(y),base)
            pred=[]
            for seed in [42,43,44]:
                s=run(keys,seed,name!='three_plain')
                pred.append(s)
                result[name+str(seed)]=metrics(s,base)
            result[name]=metrics(np.mean(pred,0),base)
        users[f'U{owner:02}']=result
        print(owner,time.ctime(),flush=True)
        macro={k:{j:float(np.mean([v[k][j] for v in users.values()])) for j in row} for k,row in result.items()}
        (O/('short.json' if short else 'summary.json')).write_text(json.dumps(dict(users=users,macro=macro),indent=2))


