from core import *
torch.set_num_threads(1)
out=Path('fusion68');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()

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
 def reliability(v):
  x=v[plans]
  repeat=(x[:,:,:,0]*x[:,:,:,1]).sum(-1).mean(2)
  p=unit(x.mean(3))
  cross=((p@p.transpose(0,1,3,2)).sum((2,3))-4)/12
  return np.stack([repeat,cross],-1)
 for seed in [42,43,44]:
  g=features('Gap',seed)
  t=features('A2',seed)
  h=features('A1',seed)
  np.save(out/f'rel_{seed}_{f}.npy',np.stack([reliability(x[1]) for x in (t,g,h)]))
  for arm,x,y in [('R4',g,t),('R7',g,features('A3',seed)),('R8',h,t),('R9',g,features('Gap',42+(seed-41)%3))]:
   _,z,_,anchor=space(unit(np.c_[a,scale*x[0],scale*y[0]]),unit(np.c_[b,scale*x[1],scale*y[1]]),u[held],w[held])
   ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
   assert np.isfinite(ans).all()
   if arm=='R4':
    err=abs(ans-np.load(f'fusion67/R4_{seed}_{f}.npy')).max()
    print(seed,f,err,flush=True)
    assert err<1e-6
   else:np.save(out/f'{arm}_{seed}_{f}.npy',ans)
print('FINISHED')
