import numpy as np,sys,json
from pathlib import Path
root=Path(sys.argv[1])
out=root/'work/vr_voice35'
D=np.load(root/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic/acc_private.npz')
a=np.load(out/'private.npz')
ix=a['indices']
words=[0,10,7,13,15,4,6,2,5,14,1,11]
assert np.array_equal(ix,np.flatnonzero(np.isin(D['word'],words)))
f=a['features']
ok=np.isfinite(f).all(1)&(f[:,:2]>0).all(1)
ix=ix[ok]
f=f[ok]
f[:,:2]=np.log(f[:,:2])
u,w=D['user'][ix],D['word'][ix]
assert len(set(zip(u,w,D['ordinal'][ix])))==len(ix)
x=D['acc'][ix]
mask=D['valid'][ix].astype(bool)
x=np.array([np.r_[b[:,m].mean(1),b[:,m].std(1)] for b,m in zip(x,mask)])
groups=[(u==i)&(w==j) for i in range(1,11) for j in words]
counts=[int(g.sum()) for g in groups]
print(len(ix),min(counts),max(counts),counts.count(0))
assert min(counts)>0
def agg(t):return np.array([t[g].mean(0) for g in groups]).reshape(10,12,-1)
Y,X=agg(f),agg(x)
assert np.isfinite(X).all()
N=np.concatenate([np.ones((10,12,1)),Y[:,:,5:]],2)
Y=Y[:,:,:5]
def residual(t,train):
 return t-N@np.linalg.lstsq(N[train],t[train],rcond=None)[0]
I,J=np.indices((10,12))
R=np.zeros_like(Y)
P=R.copy()
wins=[]
for j in range(12):
 row=[]
 for y in (Y,residual(Y,J!=j)):
    y=y-y.mean(0)
    ref=y[:,np.arange(12)!=j].mean(1)
    d=abs(ref[:,None,:]-y[None,:,j,:])
    diff=d-d[np.arange(10),np.arange(10)][:,None,:]
    row.append(((diff>0).sum(1)+.5*((diff==0).sum(1)-1))/9)
 wins.append(row)
 for i in range(10):
    train=(I!=i)&(J!=j)
    y=residual(Y,train)
    x=residual(X,train)
    x=x/np.maximum(x[train].std(0),1e-6)/np.sqrt(x.shape[-1])
    b=x[train]
    P[i,j]=x[i,j]@b.T@np.linalg.solve(b@b.T+np.eye(len(b)),y[train])
    R[i,j]=y[i,j]
wins=np.array(wins).mean(0)
def center(v):return v-v.mean(0)
def corr(p,r):
 return (p*r).sum((0,1))/np.sqrt((p*p).sum((0,1))*(r*r).sum((0,1)))
p,r=center(P),center(R)
rho=corr(p,r)
rng=np.random.default_rng(35)
null=np.array([corr(p,r[rng.permutation(10)]) for _ in range(4999)])
def within(t):return t-t.mean(1,keepdims=True)
result=dict(within_corr=corr(within(p),within(r)),user_skill=1-((P-R)**2).sum(1)/(R**2).sum(1),n=len(ix),counts_range=[min(counts),max(counts)],names=['Jitter','Shimmer','HNR','H1-H2','Tilt'],raw=wins[0].mean(0),adjusted=wins[1].mean(0),corr=rho,shuffle95=np.quantile(null,.95,axis=0),skill=1-((P-R)**2).sum((0,1))/(R**2).sum((0,1)),users={f'U{i+1:02}':wins[1,i] for i in range(10)})
s=json.dumps(result,default=lambda x:x.round(5).tolist(),allow_nan=False)
(out/'summary.json').write_text(s)
print(s)