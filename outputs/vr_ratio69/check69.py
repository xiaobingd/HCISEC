from core import *
torch.set_num_threads(1)
out=Path('ratio69');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()

lock=json.loads((out/'lock.json').read_text())
for f in range(3):
 held=np.isin(w,folds[f])
 n=np.load(f'normalization_fold{f}_private.npz')
 assert np.array_equal(n['fit_indices'],idx[~held])
 a=ref['embeddings'][f][held].astype(float)
 b=np.load(f'ref{f}.npy').astype(float)
 scale=.5/np.sqrt(2)
 cache={}
 def features(name,s):
  if (name,s) not in cache:
   if name=='Gap':
    m=ResidualPredictor(64,True)
    m.head[2]=nn.Identity()
    m.load_state_dict(load(f'fusion67/Gap_{s}_{f}.pt'))
   else:
    m=build(s,f,name,None,None,None)
    m.head[2]=nn.Identity()
   cache[name,s]=[unit(encode(m.eval(),j,n['mean'][None,:,None],n['std'][None,:,None])) for j in (idx[held],ev)]
  return cache[name,s]

 for seed in [42,43,44]:
  g,t=features('Gap',seed),features('A2',seed)
  for k,p in [(0,0),(6,1)]:
   def mix(x,i):
    return unit(np.c_[x,.5*(t if p else g)[i]])
   _,z,_,anchor=space(mix(a,0),mix(b,1),u[held],w[held])
   ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
   orig=np.load(f'paired47/{seed}_{f}.npy')[1] if p else np.load(f'split65/Gap_{seed}_{f}.npy')
   print(k,seed,f,abs(orig-ans).max(),flush=True)
