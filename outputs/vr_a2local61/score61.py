from core import *
torch.set_num_threads(1)
out=Path('paired47')
out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()
dest=Path("a2local61/paired")
dest.mkdir(exist_ok=True)
for seed in [42,43,44]:
 for arm in ['Local']:
  for fold in range(3):
   path=dest/f'{arm}_{seed}_{fold}.npy'
   if path.exists():continue
   held=np.isin(w,folds[fold])
   n=np.load(f'normalization_fold{fold}_private.npz')
   assert np.array_equal(n['fit_indices'],idx[~held])
   a=ref['embeddings'][fold][held].astype(float)
   b=np.load(f'ref{fold}.npy').astype(float)
   m=ResidualPredictor(64,True)
   folder=Path('a2local61')
   m.load_state_dict(load(folder/f'{arm}_{seed}_{fold}.pt')['model'])
   m.head[2]=nn.Identity()
   h,l=[unit(encode(m.eval(),j,n['mean'][None,:,None],n['std'][None,:,None])) for j in (idx[held],ev)]
   _,z,_,anchor=space(unit(np.c_[a,.5*h]),unit(np.c_[b,.5*l]),u[held],w[held])
   ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
   assert np.allclose(ans[0],np.load(folder/f'{arm}_{seed}_{fold}.npy'),atol=1e-6)
   np.save(path,ans)
   print(arm,seed,fold,flush=True)


keys=['FAR','FRR','HTER','EER','AUC']
c=np.searchsorted(ev,cal)
mask=U[cal,None]!=USERS
def norm(x):
    b=x[:,c]
    r=np.empty_like(x)
    for j in range(10):
        v=b[:,mask[:,j],j]
        r[:,:,j]=(x[:,:,j]-v.mean(1,keepdims=True))/v.std(1,keepdims=True).clip(1e-7)
    return r
def score(x):
    s=x-np.stack([np.delete(x,j,axis=2).max(2) for j in range(10)],2)
    tau=np.array([np.nextafter(np.quantile(b[mask],.95,method='higher'),np.inf) for b in s[:,c]])
    def fixed(y,v):
        # Descriptive query ROC. Never use these cutoffs to make decisions.
        neg=np.sort(v[~y])[::-1]
        return [100*np.mean(v[y]<=neg[int(f*len(neg))]) for f in (.01,.03,.05)]
    def measure(ids,sel):
        z=s[sel,np.searchsorted(ev,ids)]-tau[sel,None]
        return np.array([[100*m[k] for k in keys]+fixed(U[ids]==j+1,z[:,j]) for j in range(10) for m in [independent_metrics(U[ids]==j+1,z[:,j],0)]])
    return np.array([measure(q,np.zeros(len(q),int))]+[measure(test,(np.searchsorted(words,W[test])+r)%11+1) for r in range(11)])

res={};data={};devres={}
for arm in ['A1','A2','ID39','Joint','Protect','Local']:
 rows=[]
 for seed in (42,43,44):
  def read(f):
   if arm=='A2':return np.load(out/f'{seed}_{f}.npy',mmap_mode='r')[1]
   return np.load((Path('paired53') if arm=='A1' else dest if arm=='Local' else Path('paired60'))/f'{arm}_{seed}_{f}.npy')
  x=np.mean([read(f) for f in range(3)],0)
  b=score(x)
  s=x[0]-np.stack([np.delete(x[0],j,1).max(1) for j in range(10)],1)
  devrows=[]
  for _,ac,te in trials[1:]:
   tau=np.nextafter(np.quantile(s[np.searchsorted(ev,ac)][U[ac,None]!=USERS],.95,method='higher'),np.inf)
   devrows.append([[100*m[k] for k in keys] for j in range(10) for m in [independent_metrics(U[te]==j+1,s[np.searchsorted(ev,te),j],tau)]])
  devres.setdefault(arm,[]).append(np.mean(devrows,0).tolist())
  cross=b[2:].mean(0)
  rows.append(np.stack([b[1],cross,cross-b[1],b[0]]))
 r=np.array(rows)
 assert r.shape==(3,4,10,8)
 data[arm]=r
 res[arm]=dict(mean=r.mean((0,2)).tolist(),user=r.mean(0).tolist(),seed=r.mean(2).tolist())
 print(arm,r.mean((0,2)).round(4),flush=True)
ix=np.random.default_rng(6001).integers(0,10,(10000,10))
pairs={}
for a,b in [('Local',name) for name in data if name!='Local']:
 delta=data[a]-data[b]
 v=delta.mean(0)
 ci=np.quantile(v[:,ix].mean(2),[.025,.975],axis=1)
 def ok(r):return ((r[:,1,:,:2]<0).all(2)&(r[:,2,:,3]<0)).sum().item()
 pairs[a+'-'+b]=dict(delta=v.mean(1).tolist(),lo=ci[0].tolist(),hi=ci[1].tolist(),users=ok(v[None]),seeds=ok(delta.mean(2,keepdims=True)))
(dest.parent/'summary.json').write_text(json.dumps(dict(metrics=keys+['FRR@1','FRR@3','FRR@5'],conditions=['covered','cross','gap','original647'],arms=res,pairs=pairs,dev=devres),allow_nan=False))
