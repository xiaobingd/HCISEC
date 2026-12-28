import numpy as np,itertools,json
from pathlib import Path
folds=[[0,10,7,13],[15,4,6,2],[5,14,1,11]]
words=np.ravel(folds)
ds=[np.load('t_42_%d.npz'%i) for i in range(3)]
ix=ds[0]['indices']
u,w,o=[np.load(k+'.npy')[ix] for k in ['user','word','ordinal']]
assert np.array_equal(ix,np.flatnonzero(np.isin(np.load('word.npy'),words)))
Y=np.full((len(ix),39),np.nan)
for f,d in enumerate(ds):
 j=d['mask']
 assert np.array_equal(ix,d['indices']) and not np.isin(w[j],folds[f]).any()
 y=d['target']*d['std']+d['mean']
 both=j&np.isfinite(Y).all(1)
 assert np.allclose(Y[both],y[both],atol=1e-5)
 Y[j]=y[j]
import base64,zlib
V=np.frombuffer(zlib.decompress(base64.b64decode(Path('film36.b64').read_bytes())),dtype='<f4').reshape(len(ix),6).astype(float)
valid=np.isfinite(Y).all(1)&np.isfinite(V).all(1)
X=np.load('acc.npy',mmap_mode='r')[ix].astype(float)
raw=X
X=np.c_[X.mean(2),X.std(2)]
assert np.load('valid.npy')[ix].all()
cells=[]
for i in range(1,11):
 for k in words:
    j=np.flatnonzero(valid&(u==i)&(w==k))
    assert len(j)>=2 and len(set(o[j]))==len(j)
    cells.append(j[np.argsort(o[j])])
print(valid.sum(),min(map(len,cells)),max(map(len,cells)))
def center(z):return z-z.mean(-2,keepdims=True)-z.mean(-3,keepdims=True)+z.mean((-2,-3),keepdims=True)
import torch
from torch import nn
torch.set_num_threads(1)
def stats(z):return np.concatenate([z.mean(2),z.std(2)],1)
segments=np.concatenate([stats(z) for z in np.array_split(raw,4,2)],1)
cache={}
def fit(f,i,j,r,t):
 key=f,i,j
 if key in cache:return cache[key]
 torch.manual_seed(44)
 idx=np.flatnonzero(valid&np.isin(u,r+1)&np.isin(w,words[t]))
 a=torch.tensor(raw,dtype=torch.float)
 x=a[idx]
 a=(a-x.mean((0,2),True))/x.std((0,2),keepdim=True).clamp_min(1e-5)
 net=nn.Sequential(nn.Conv1d(147,24,5,4,2),nn.GELU(),
    nn.Conv1d(24,24,3,padding=2,dilation=2),nn.GELU(),
    nn.Conv1d(24,24,3,padding=3,dilation=3),nn.GELU())
 head=nn.Linear(72,8)
 opt=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=.003)
 def encode(x):
    layers=[]
    for n,m in enumerate(net):
        x=m(x)
        if n%2:layers.append(x)
    return torch.cat(layers,1)
 labels=torch.tensor(np.searchsorted(r,u[idx]-1),dtype=torch.long)
 for _ in range(32):
    q=torch.randint(len(idx),(24,))
    loss=nn.functional.cross_entropy(head(encode(a[idx[q]]).mean(2)),labels[q])
    opt.zero_grad()
    loss.backward()
    opt.step()
 with torch.no_grad():
    z=torch.cat([encode(b) for b in a.split(64)]).numpy()
 cache[key]=np.concatenate([stats(b) for b in np.array_split(z,4,2)],1).astype(float)
 if len(cache)%15==0:print(len(cache),flush=True)
 return cache[key]
def predict(x,y):
 out=[]
 for f in range(3):
    v=np.arange(4*f,4*f+4)
    t=np.delete(np.arange(12),v)
    for i,j in itertools.combinations(range(10),2):
        r=np.delete(np.arange(10),[i,j])
        def feat(z):
            a=z[:,r][:,:,t]
            scale=a.std((0,1,2)).clip(1e-6)
            train=center(a.mean(0)/scale).reshape(64,-1)
            h=(z[:,i,v]-z[:,j,v])/scale
            return train,h-h.mean(1,keepdims=True)
        A,H=feat(agg(fit(f,i,j,r,t)) if x is None else x)
        B,T=feat(y)
        D,R=feat(nuisance)
        ab=np.linalg.lstsq(D,B,rcond=None)[0]
        aa=np.linalg.lstsq(D,A,rcond=None)[0]
        B-=D@ab
        T-=R@ab
        A-=D@aa
        H-=R@aa
        K=A@A.T
        P=H@A.T@np.linalg.solve(K+np.eye(64)*np.trace(K)/64,B)
        for k,Q in enumerate((T,T[::-1])):
            out.append([i,j,f,k,np.sum(Q**2),np.sum((Q-P)**2),np.sum(P*Q),np.sum(P**2)])
 a=np.array(out)
 def stat(m):
    b,c,d,e=a[m,4:].sum(0)
    return [round(100*(1-c/b),4),round(d/np.sqrt(b*e),5)]
 return [dict(total=stat(a[:,3]==k),folds=[stat((a[:,3]==k)&(a[:,2]==f)) for f in range(3)],users=[stat((a[:,3]==k)&((a[:,0]==i)|(a[:,1]==i))) for i in range(10)]) for k in (0,1)]
result={}
for split in ('earlylate','alternate'):
 def agg(z):
    return np.array([[z[j[h::2] if split=='alternate' else np.array_split(j,2)[h]].mean(0) for j in cells] for h in range(2)]).reshape(2,10,12,-1)
 x,y=agg(X),agg(Y)
 nuisance=agg(V[:,3:])
 for k,a in enumerate([x,agg(segments),None]):
    for name,target in [('spec',y[:,:,:,7:]),('full',y)]:
        p=predict(a,target)
        result[split+str(k)+name]=p
        print(split,k,name,p[1]['total'],flush=True)
        Path('rep44.json').write_text(json.dumps(result,separators=(',',':')))
