from pathlib import Path
import sys,time,torch,numpy as np
from torch import nn
import os
D=Path(os.environ["HCISEC_PRIVATE_ROOT"])
torch.set_num_threads(1)
out=Path(__file__).resolve().parent
pool=out.parent/'vr_ae_ablate'
def embed(z):
    return torch.cat([z.mean(-1),z.std(-1),*(i.mean(-1) for i in z.chunk(4,-1))],1).flatten(1)
chunks=[]
for i in range(1,11):
    with np.load(pool/f'private{i}.npz') as d:
        chunks.append((d['x'],np.full(len(d['x']),i),d['w'],d['r']))
x,u,w,r=map(np.concatenate,zip(*chunks))
device="cuda" if torch.cuda.is_available() else "cpu"
T=torch.tensor(x,dtype=torch.float32,device=device)/127.5-1
W=torch.tensor(w,device=device)

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
import json
with np.load(D/'acc_eval_private.npz') as d:
    index={tuple(key):i for i,key in enumerate(zip(d['u'],d['w'],d['r']))}
    assert len(index)==len(x)==3199
    raw=d['acc192'][[index[key] for key in zip(u,w,r)]]
fit=r<3
q=r>=5
ids=range(1,11)
first=np.array([[np.flatnonzero(fit&(u==i)&(w==j))[np.argmin(r[fit&(u==i)&(w==j)])] for j in range(40)] for i in ids])
def unit(z):return z/np.maximum(1e-12,np.linalg.norm(z,axis=-1,keepdims=True))
def score(z,personal=False):
    cells=z[first]
    a=(cells-cells.mean(1,keepdims=True)).reshape(400,-1)
    _,s,v=np.linalg.svd(a,full_matrices=False)
    z=unit(z+(z@v.T)@((1/np.sqrt(1+s*s/(s@s/z.shape[1]))-1)[:,None]*v))
    p=np.array([unit(np.stack([z[fit&(w==j)&(u==i)].mean(0) for i in ids])) for j in range(40)])
    if personal:
        p=np.broadcast_to(np.stack([unit(z[fit&(u==i)].mean(0)) for i in ids]),p.shape)
    t=np.einsum('nd,nkd->nk',z,p[w])
    return np.stack([t[:,i]-np.delete(t,i,axis=1).max(1) for i in range(10)])
acc=score(raw)


assert len(set(zip(u,w,r)))==3199 and fit.sum()==1199 and q.sum()==1200
cal=(r>=3)&(r<5)
gen=out.parent/'vr_generated_template'/'relative23_private'
def std(v,m):return (v-v[m].mean(0))/np.maximum(1e-8,v[m].std(0))
data={}
for key in ['T7','T8','T6','AE','AE43','AE44','NoGAN42','NoGAN43','NoGAN44']:
    root=gen if key in ['T7','T8','AE'] else out.parent/'vr_dual_separate'/'relative23_private' if key=='T6' else pool/'relative23_private'
    rows=[]
    for i in ids:
        with np.load(root/f'{key}_{i}.npz') as d:
            assert np.allclose(d['z'][:,0],std(acc[i-1],cal&(u!=i)),atol=1e-4)
            rows.append(np.c_[d['z'][:,1:],-d['audio'],-d['err']])
    data[key]=np.stack(rows)
data['S2']=np.stack([np.load(out.parent/'vr_b0_complements'/f's2_{i}.npy') for i in ids])[:,:,None]
rows=[]
for i in ids:
    mask=fit&(u==i)
    lo,hi=torch.quantile(T[mask].flatten(),torch.tensor([.01,.99],device=device))
    x0=(2*(T-lo)/(hi-lo)-1).clamp(-1,1)
    def branch(vec):
        h=embed(vec).cpu().numpy()
        p=score(unit(StandardScaler().fit(h[mask]).transform(h)))[i-1]
        ref=torch.stack([vec[mask&(w==j)].mean(0) for j in range(40)])
        return p,-(vec-ref[W]).abs().mean((1,2,3)).cpu().numpy()
    l,d1=branch(x0.mean(1,keepdim=True))
    h,d2=branch(x0)
    rows.append(np.c_[acc[i-1],l,h,d1,d2])
    print(i,flush=True)
data['ACC']=np.stack(rows)
np.savez(out/'private.npz',u=u,r=r,w=w,**data)
print('ready')