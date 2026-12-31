"""Run in the authorized A1/A2 cache."""
from core import *
import os,gc
torch.set_num_threads(1)
out=Path('freq76');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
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
 drop={'G2':list(range(4)),'G3':list(range(6,39)),'G4':[6],'G5':[],'G6':removed('R4',seed)}[arm]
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
  if arm=='G3':loss=F.huber_loss(p[:,:6],t[:,:6])
  elif arm=='G5':
   loss=(.5*F.huber_loss(p[:,:7],t[:,:7])+.5*F.huber_loss(p[:,7:],t[:,7:])+3/7*F.huber_loss(p[:,:6],t[:,:6]))*.7
  else:loss=.5*(F.huber_loss(p[:,a],t[:,a])+F.huber_loss(p[:,b],t[:,b]))
  loss.backward()
  nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
  opt.step()
  if step in [1,20,100,250,500]:print(seed,fold,arm,step,round(time.time()-start,2),float(loss.detach()),flush=True)
 m.head[2]=nn.Identity()
 h,l=[unit(encode(m.eval(),k,mean,std)) for k in (idx[held],ev)]
 a=ref['embeddings'][fold][held].astype(float)
 b=np.load(f'ref{fold}.npy').astype(float)
 g=ResidualPredictor(64,True)
 g.head[2]=nn.Identity()
 g.load_state_dict(load(f'fusion67/Gap_{seed}_{fold}.pt'))
 x,y=[unit(encode(g.eval(),k,mean,std)) for k in (idx[held],ev)]
 scale=.5/np.sqrt(2)
 _,z,_,anchor=space(unit(np.c_[a,scale*x,scale*h]),unit(np.c_[b,scale*y,scale*l]),u[held],w[held])
 ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
 assert np.isfinite(ans).all()
 with path.with_suffix('.tmp').open('wb') as f:np.save(f,ans)
 path.with_suffix('.tmp').replace(path)
 print('done',path,flush=True)
for seed in (42,43,44):
 for arm in ['G5','G2','G3','G4','G6']:
  for fold in range(3):
   one(seed,fold,arm);gc.collect()
print('FINISHED',flush=True)
