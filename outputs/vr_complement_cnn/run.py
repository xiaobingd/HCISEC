"""Frozen feature audit. All inputs private, output aggregates only."""
from pathlib import Path
import numpy as np
import json, time
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

D=Path('D:/Codex/HCISEC')
P=D/'work/vr_feature_probe'
O=D/'outputs/vr_feature_probe'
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
O=D/'outputs/vr_complement_cnn'
cal=r==4
train=r==3
t=torch.from_numpy(data['spectrogram'])
raw=torch.cat([t.mean(-1),t.std(-1),*(v.mean(-1) for v in t.chunk(4,-1))],1).flatten(1).numpy()

def maps(v,ref,idx):
    sc=StandardScaler().fit(v[fit&who])
    y=sc.transform(v)
    a=sc.transform(ref)
    indices=[]
    for j in range(40):
        ids=np.flatnonzero(w[idx]==j)
        assert len(ids)>=2
        indices.append(np.resize(ids,3))
    tmp=a[np.array(indices)][w]
    return torch.tensor(np.abs(y[:,None]-tmp).clip(0,5).reshape(len(u),3,-1,80),dtype=torch.float32)

class Fusion(nn.Module):
    def __init__(self,channels,n):
        super().__init__()
        self.filters=nn.ModuleList([nn.Sequential(nn.Conv1d(c,6,5,stride=2,padding=2),nn.SiLU(),
            nn.Conv1d(6,4,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool1d(4),nn.Flatten()) for c in channels])
        self.head=nn.Sequential(nn.Linear(n+16*len(channels),12),nn.SiLU(),nn.Linear(12,1))
    def forward(self,s,views):
        z=[s[:,None].expand(-1,3,-1)]
        for net,v in zip(self.filters,views):
            z.append(net(v.flatten(0,1)).reshape(len(s),3,-1))
        return 2*s[:,0,None]+self.head(torch.cat(z,-1)).squeeze(-1)

def run(keys,seed,hard=True):
    torch.manual_seed(seed)
    a=np.stack([scores[k] for k in ['ACC']+keys],1)
    a=torch.tensor(StandardScaler().fit(a[train]).transform(a),dtype=torch.float32)
    views=[inputs[k] for k in keys]
    model=Fusion([v.size(2) for v in views],a.size(1))
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.01)
    ix=np.flatnonzero(train)
    pos=np.flatnonzero(who[ix])
    neg=np.array([np.flatnonzero((w[ix]==w[ix[i]])&~who[ix]) for i in pos])
    assert neg.shape==(40,9)
    batch=[v[ix] for v in views]
    for step in range(60):
        z=model(a[ix],batch)
        s=z.mean(1)
        loss=F.softplus(-s[pos]).mean()+F.softplus(s[neg]).mean()
        if hard:
            top=s[neg].topk(2,1).values
            base=a[ix,0]*2
            gap=(base[pos,None]-base[neg].topk(2,1).values).clamp(0,2)
            loss=loss+.4*F.softplus(.2+gap+top-s[pos,None]).mean()+.1*z[pos].var(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return np.concatenate([model(a[i:i+128],[v[i:i+128] for v in views]).mean(1).numpy() for i in range(0,len(u),128)])

users={}
with threadpool_limits(2):
    wx=white(x)
    for owner in range(1,7):
        who=u==owner
        d=np.load(P/f'private{owner}.npz')
        ix=d['match']
        assert np.all(fit[ix]&who[ix]) and len(set(ix))==len(ix)
        scores={'ACC':margin(wx,fit)}
        inputs={}
        for k,v in [('raw',raw),('GA',d['ga']),('CA',d['ca'])]:
            scores[k]=margin(white(unit(StandardScaler().fit(v[fit&who]).transform(v))),fit)
            inputs[k]=maps(v,v[fit&who],np.flatnonzero(fit&who))
        inputs['CY']=maps(d['ga'],d['cy'],ix)
        sc=StandardScaler().fit(d['ga'][ix])
        ref=unit(sc.transform(d['cy']))
        proto=unit(np.stack([ref[w[ix]==j].mean(0) for j in range(40)]))
        scores['CY']=(unit(sc.transform(d['ga']))*proto[w]).sum(1)
        base=scores['ACC']
        result={'ACC':metrics(base,base)}
        for name,keys in [('ACCnet',[]),('raw',['raw']),('GA',['GA']),('three_plain',['GA','CA']),('three',['GA','CA']),('four',['GA','CA','CY'])]:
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
        print(owner,flush=True)
        macro={k:{j:float(np.mean([v[k][j] for v in users.values()])) for j in row} for k,row in result.items()}
        (O/'summary.json').write_text(json.dumps(dict(users=users,macro=macro),indent=2))
