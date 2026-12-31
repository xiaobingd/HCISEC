from core import *
torch.set_num_threads(1)
out=Path('hard75');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()



seeds=[42,43,44]
def read(name,seed):
 if name.startswith('R'):
  path='fusion68' if name=='R7' else 'fusion67'
 else:
  path='.' if name.startswith('A') else 'ablate63'
 name=name.replace('rand','R')
 x=np.mean([np.load(f'{path}/{name}_{seed}_{f}.npy') for f in range(3)],0)
 if x.ndim==2:x=x[None]
 assert x.shape[1:]==(len(ev),10) and np.isfinite(x).all()
 return x-np.stack([np.delete(x,i,2).max(2) for i in range(10)],2)
def scores(x,ids,c,rot):
 C=x[:,np.searchsorted(ev,c)]
 imp=C[:,U[c,None]!=USERS]
 gen=C[:,U[c,None]==USERS]
 t=np.nextafter(np.quantile(imp,.95,axis=1,method='higher'),np.inf)
 z=(x-t[:,None,None])/imp.std(1)[:,None,None]
 # monotone scale check using equal-weight calibration class CDF
 k=(np.searchsorted(words,W[ids])[None,:]+np.arange(1,11)[:,None])%11+1 if rot else np.zeros((1,len(ids)),int)
 b=np.searchsorted(ev,ids)
 v=x[k,b]
 rank=np.empty_like(v)
 for l in np.unique(k):
  rank[k==l]=sum(np.searchsorted(np.sort(h[l]),v[k==l])/len(h[l]) for h in (imp,gen))*50
 return np.stack([z[k,b],rank],-1)
def measure(X,ids):
 # seed, arm, rotation, query, account, feature
 res=[]
 for i in range(10):
  byclass=[]
  for genuine in (True,False):
   a=X[:,:,:,(U[ids]==USERS[i])==genuine,i,:]
   # keep identical trial identities across methods for a selector
   assert a.shape[3]>0 and a.shape[:2]==X.shape[:2]
   n=int(np.ceil(.2*a.shape[3]))
   modes=[]
   for mode in ('same','independent'):
    key=a[:,0,:,:,0]
    if mode=='independent':key=(key.sum(0)-key)/2
    order=np.argsort(key if genuine else -key,axis=-1,kind='stable')[...,:n]
    s=np.take_along_axis(a,order[:,None,:,:,None],axis=3)
    err=(s[...,0]<0) if genuine else (s[...,0]>=0)
    full=(a[...,0]<0) if genuine else (a[...,0]>=0)
    modes.append(np.stack([s[...,0].mean((2,3)),s[...,1].mean((2,3)),100*err.mean((2,3)),100*full.mean((2,3))],-1))
   byclass.append(np.stack(modes,2))
  res.append(np.concatenate(byclass,-1))
 return np.stack(res,3)
report=dict(metrics=['own_z','own_percentile','hard_FRR','FRR','imp_z','imp_percentile','hard_FAR','FAR'],modes=['same','independent'])
allarms=['R6','R4','R5','R7','A1','A2','F2','F3','F4','F5','F6','rand4','rand2','rand1','rand16']
raw=[[read(n,s) for n in allarms] for s in seeds]
for key,parts in [('cross',[(test,cal)]),('fixed',[(test,cal)]),('dev',[(b,a) for _,a,b in trials[1:]])]:
 names=allarms[:4] if key=='cross' else allarms
 vals=[]
 for ids,c in parts:
  assert not np.intersect1d(ids,c).size
  X=np.array([[scores(x if key=='cross' else x[:1],ids,c,key=='cross') for x in row[:len(names)]] for row in raw])
  vals.append(measure(X,ids))
 data=np.mean(vals,0)
 report[key]={}
 for i,n in enumerate(names):
  v=data[:,i]
  report[key][n]=dict(mean=v.mean((0,2)).tolist(),seed=v.mean(2).tolist(),user=v.mean(0).tolist())
  print(key,n,v.mean((0,2))[1].round(4))
 if key=='cross':
  assert np.allclose(data[:,1,0].mean((0,1))[[7,3]],[4.286,3.88],atol=.001)
(out/'result.json').write_text(json.dumps(report,allow_nan=False))
