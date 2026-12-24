"""Run on CPU from vr_t8_repeat48000. Input caches stay private."""
from pathlib import Path
import json,os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve,roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.backends.mkldnn.enabled=False
D=np.load('../vr_complement_gate/private.npz')
u,w,r=[D[k].astype(int) for k in ['u','w','r']]
assert len(set(zip(u,w,r)))==len(u)==3199
assert (r<3).sum()==1199 and (r>=5).sum()==1200
ids=np.arange(1,11)
def unit(z):
    return z/np.maximum(1.e-8,np.linalg.norm(z,axis=-1,keepdims=True))
def train(x,y,fit,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first=nn.Conv1d(60,24,1)
            self.blocks=nn.ModuleList([nn.Conv1d(24,24,3,padding=d,dilation=d,groups=1) for d in (1,2,4)])
            self.h=nn.Linear(144,64)
            self.out=nn.Linear(64,32)
        def forward(self,b):
            t=F.gelu(self.first(b))
            a=[]
            for block in self.blocks:
                t=t+F.gelu(block(t))
                a.extend((t.mean(-1),t.std(-1)))
            return F.gelu(self.h(torch.cat(a,1)))
    model=Net()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    idx=np.flatnonzero(fit)
    xt=torch.from_numpy(x)
    yt=torch.from_numpy(((y-y[fit].mean(0))/y[fit].std(0).clip(.001)).astype('float32'))
    for _ in range(150):
        j=rng.choice(idx,24,replace=False)
        opt.zero_grad()
        loss=F.huber_loss(model.out(model(xt[j])),yt[j])
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.cat([model(t) for t in xt.split(64)]).numpy()
def threshold(a,b):
    f,t,z=roc_curve(b,a,drop_intermediate=False)
    return z[np.lexsort((f,f+1-t,np.maximum(f,1-t)))[0]]
def metrics(a,b,t):
    fa=int((a[~b]>=t).sum())
    fr=int((a[b]<t).sum())
    f,v,_=roc_curve(b,a,drop_intermediate=False)
    e=float(np.interp(0,f+v-1,f))
    return [fa,fr,int((~b).sum()),int(b.sum()),round(e*100,5),round(roc_auc_score(b,a),6)]
def evaluate(z,owners,k,arm):
    labels=u[:,None]==owners
    # Fit and lock on different known-user repetitions.
    fit=(r==3)&k
    cal=(r==4)&k
    test=(r>=5)&((~k)|np.isin(u,owners))
    assert fit.sum()==cal.sum()==320
    # No held identity in standardization, competition, classifier or cutoff.
    imp=fit[:,None]&~labels
    mean=np.stack([a[mask].mean(0) for a,mask in zip(z.transpose(1,0,2),imp.T)])
    sd=np.stack([a[mask].std(0) for a,mask in zip(z.transpose(1,0,2),imp.T)])
    v=(z-mean)/sd.clip(1e-7)
    c=np.stack([np.delete(v,j,axis=1).max(1) for j in range(8)],1)
    a=np.concatenate([v,v-c],axis=2)
    def flat(a):return a.reshape(-1,a.shape[-1])
    model=LogisticRegression(C=.02,class_weight={0:1,1:7},max_iter=500)
    model.fit(flat(a[fit]),labels[fit].ravel().astype(int))
    scores=model.decision_function(flat(a)).reshape(labels.shape)
    cut=threshold(scores[cal].ravel(),labels[cal].ravel())
    # Reuse genuine claims for the seen-impostor diagnostic only.
    rows=[]
    for j,i in enumerate(owners):
        q=test&((u==i)|~k)
        assert q.sum()==360 and labels[q,j].sum()==120
        m=metrics(scores[q,j],labels[q,j],cut)
        seen=test&k&(u!=i)
        rows.append([int(i),*m,int((scores[seen,j]>=cut).sum())])
    return rows
def run():
    X=[]; raw=[]
    for i in ids:
        with np.load(f'inputs48000/private{i}.npz') as d:
            assert np.array_equal(d['w'],w[u==i]) and np.array_equal(d['r'],r[u==i])
            x=d['x'].astype('float32')/255
            # Keep time and all three axes. Average 4 adjacent bins and 4 frames.
            X.append(x.reshape(len(x),3,20,4,20,4).mean((3,5)).reshape(len(x),60,20))
            raw.append(np.concatenate([x.mean(-1),x.std(-1)],axis=2).reshape(len(x),-1))
    X=np.concatenate(X);raw=np.concatenate(raw)
    out=[]
    for fold in range(5):
        held=ids[fold*2:fold*2+2]
        k=~np.isin(u,held)
        owners=np.setdiff1d(ids,held)
        fit=k&(r<3)
        y=np.zeros((len(u),32),np.float32)
        for i in owners:
            with np.load(f'inputs48000/private{i}.npz') as d:
                j=np.flatnonzero(u==i)[d['ix']]
                assert np.array_equal(np.sort(j),np.flatnonzero((u==i)&fit))
                b=d['y'].astype('float32').reshape(len(j),16,5,80).mean(2)
                b-=b.mean(1,keepdims=True)
                lo,mid,hi=np.percentile(b,[25,50,75],axis=2)
                y[j]=np.c_[mid,hi-lo]
        x=(X-X[fit].mean((0,2),keepdims=True))/X[fit].std((0,2),keepdims=True).clip(.001)
        def features(v):
            v=(v-v[fit].mean(0))/v[fit].std(0).clip(1e-6)
            p=np.stack([[v[fit&(u==i)&(w==j)].mean(0) for i in owners] for j in range(40)])
            sim=np.einsum('nd,nkd->nk',unit(v),unit(p)[w])
            l1=np.stack([-np.abs(v-p[w,j]).mean(1) for j in range(8)],1)
            return np.stack([sim,l1],2)
        base=features(raw)
        # Only raw negative template/cycle L1. Never use cached 10-way margins.
        cyc=D['T8'][owners-1,:,-2:].transpose(1,0,2)
        assert np.all(cyc<=0) and np.isfinite(cyc).all()
        for j,i in enumerate(owners):
            with np.load(f'../vr_generated_template/relative23_private/T8_{i}.npz') as d:
                np.testing.assert_allclose(cyc[:,j],-np.c_[d['audio'],d['err']])
        arms={'ACC':base,'T8':np.concatenate([base,cyc],2)}
        for key,targets in [('audio',y),('shuffle',y.copy())]:
            if key=='shuffle':
                for word in range(40):
                    for rep in range(3):
                        idx=np.flatnonzero(fit&(w==word)&(r==rep))
                        targets[idx]=y[np.roll(idx,1)]
            aux=features(train(x,targets,fit,42))
            arms[key]=np.concatenate([base,aux],2)
            arms['joint_'+key]=np.concatenate([base,cyc,aux],2)
        block={key:evaluate(z,owners,k,key) for key,z in arms.items()}
        out.append(dict(held=held.tolist(),arms=block))
        print(fold,{key:np.array(v)[:,1:3].sum(0).tolist() for key,v in block.items()},flush=True)
        Path('unseen_v1.tmp').write_text(json.dumps(out))
        os.replace('unseen_v1.tmp','unseen_v1.json')
if __name__=='__main__':run()
