"""Run in the authorized A1/A2 cache."""
from core import *
import os,gc
torch.set_num_threads(1)
out=Path('ablate63');out.mkdir(exist_ok=True)
groups={'F2':range(4),'F3':range(4,6),'F4':[6],'F5':range(7,23),'F6':range(23,39)}
def removed(arm,seed):
 if arm in groups:return list(groups[arm])
 n=int(arm[1:])
 rng=np.random.default_rng(seed*100+n)
 while True:
  r=sorted(map(int,rng.choice(range(7,39) if n==16 else range(7),n,replace=False)))
  if all(r!=list(g) for g in groups.values()):return r
assert len(idx)==621 and V[idx].all()
def one(seed,fold,arm):
 path=out/f'{arm}_{seed}_{fold}.npy'
 if path.exists():return
 held=np.isin(w,folds[fold])
 n=np.load(f'normalization_fold{fold}_private.npz')
 d=np.load(f't_{seed}_{fold}.npz')
 assert np.array_equal(d['indices'],idx) and np.array_equal(n['fit_indices'],idx[~held])
 mean,std=n['mean'][None,:,None],n['std'][None,:,None]
 ok=d['mask'].astype(bool);batches=d['batches']
 assert not held[ok].any() and not held[batches].any() and batches.shape==(500,40)
 drop=removed(arm,seed)
 print(arm,seed,fold,drop)
 a=[i for i in range(7) if i not in drop]
 b=[i for i in range(7,39) if i not in drop]
 target=torch.tensor(d['target'])
 torch.manual_seed(seed)
 m=ResidualPredictor(64,True)
 torch.randn(10,64)
 params=list(m.parameters())
 opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
 start=time.time()
 for step,j in enumerate(batches,1):
  opt.zero_grad()
  pred=m(torch.from_numpy((raw[idx[j]]-mean)/std),torch.from_numpy(V[idx[j]]))
  p,t=pred[ok[j]],target[j][ok[j]]
  loss=.5*(F.huber_loss(p[:,a],t[:,a])+F.huber_loss(p[:,b],t[:,b]))
  loss.backward()
  nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
  opt.step()
  if step in [1,20,100,250,500]:print(seed,fold,arm,step,round(time.time()-start,2),float(loss.detach()),flush=True)
 m.head[2]=nn.Identity()
 h,l=[unit(encode(m.eval(),k,mean,std)) for k in (idx[held],ev)]
 a=ref['embeddings'][fold][held].astype(float)
 b=np.load(f'ref{fold}.npy').astype(float)
 _,z,_,anchor=space(unit(np.c_[a,.5*h]),unit(np.c_[b,.5*l]),u[held],w[held])
 ans=np.column_stack([dual_column(z,np.searchsorted(ev,reg[j]),anchor[j]) for j in range(10)])
 assert np.isfinite(ans).all()
 with path.with_suffix('.tmp').open('wb') as f:np.save(f,ans)
 path.with_suffix('.tmp').replace(path)
 print('done',path,flush=True)
for seed in (42,43,44):
 for arm in ['F2','R4','F3','R2','F4','R1','F5','F6','R16']:
  for fold in range(3):
   one(seed,fold,arm);gc.collect()
print('FINISHED',flush=True)
