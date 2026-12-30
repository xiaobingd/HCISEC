from core import *
torch.set_num_threads(1)
out=Path('match66');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()
def train(seed,fold,arm):
 path=out/f'{arm}_{seed}_{fold}.npy'
 if path.exists():return
 held=np.isin(w,folds[fold])
 n=np.load(f'normalization_fold{fold}_private.npz')
 d=np.load(f't_{seed}_{fold}.npz')
 jall=d['batches']
 assert np.array_equal(d['indices'],idx) and np.array_equal(n['fit_indices'],idx[~held])
 assert jall.shape==(500,40) and not held[jall].any()
 mean,std=n['mean'][None,:,None],n['std'][None,:,None]
 rng=np.random.default_rng(seed*10+fold)
 fit=np.flatnonzero(~held)
 base192=unit(ref['embeddings'][fold].astype(float))
 cells={(i,l):np.flatnonzero((u==i)&(w==l)) for i in USERS for l in np.unique(w[fit])}
 assert min(map(len,cells.values()))>=3
 partitions=np.array([[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]])
 torch.manual_seed(seed)
 m=ResidualPredictor(64,True)
 m.head[2]=nn.Identity()
 head=nn.Parameter(torch.randn(10,64))
 params=[*m.parameters(),head]
 opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
 eye=torch.eye(10,dtype=torch.bool)
 for k,j in enumerate(jall):
  opt.zero_grad()
  z=m(torch.from_numpy((raw[idx[j]]-mean)/std),torch.from_numpy(V[idx[j]]))
  lid=identity_loss(z,head,torch.tensor(u[j]).long(),torch.tensor(w[j]).long())
  if k%25==0:
   features=unit(encode(m.eval(),idx[fit],mean,std))
   m.train()
   bank=np.zeros((len(idx),256))
   bank[fit]=unit(np.c_[base192[fit],.5*features])
  query=F.normalize(torch.cat([torch.tensor(base192[j],dtype=z.dtype),.5*F.normalize(z,dim=1)],1),dim=1)
  losses=[]
  for l in np.unique(w[j]):
   others=rng.permutation(np.setdiff1d(np.unique(w[fit]),[l]))
   anchors=others[4:]
   ii=np.flatnonzero(np.isin(w,anchors))
   _,trans,_,anc=space(bank[ii],bank[fit],u[ii],w[ii])
   cache=np.zeros_like(bank);cache[fit]=trans
   # same whitening transform, expressed as a differentiable matrix

   means=np.array([[bank[cells[i,o]].mean(0) for o in sorted(anchors)] for i in USERS])
   noise=(means-means.mean(1,keepdims=True)).reshape(-1,256)
   _,s,axes=np.linalg.svd(noise,full_matrices=False)
   matrix=np.eye(256)+axes.T@((1/np.sqrt(1+s*s/((s*s).sum()/256))-1)[:,None]*axes)
   assert np.allclose(unit(bank[fit]@matrix),trans,atol=1e-6)
   pos=np.flatnonzero(w[j]==l)
   qx=F.normalize(query[pos]@torch.tensor(matrix,dtype=z.dtype),dim=1)
   target=torch.tensor(u[j[pos]]-1,dtype=torch.long)
   def sample(word):
    return np.array([rng.choice(cells[i,word],2,replace=False) for i in USERS])
   common=[sample(o) for o in others[:3]]
   alt=sample(others[3])
   def proto(last):
    rows=np.stack(common+[last],1)
    assert not held[rows].any()
    means=cache[rows].mean(2)
    dirs=unit(means)[:,partitions]
    quality=(dirs[:,:,:,0]*dirs[:,:,:,1]).sum((2,3))
    centers=means[np.arange(10)[:,None,None],partitions[quality.argmax(1)]].mean(2)
    return unit(unit(centers)+anc[:,None])
   p=proto(alt)
   if k==0:
    assert all(np.allclose((trans@p[i].T).max(1),dual_column(cache,np.stack(common+[alt],1)[i],anc[i])[fit]) for i in range(10))
   same=sample(l)
   pc=[]
   for jj in j[pos]:
    last=same.copy()
    ids=cells[u[jj],l]
    last[u[jj]-1]=rng.choice(ids[ids!=jj],2,replace=False)
    assert jj not in last
    pc.append(proto(last))
   def margin(p):
    sims=(qx[:,None,None,:]*torch.tensor(p,dtype=z.dtype)).sum(-1).amax(-1)
    return sims.gather(1,target[:,None]).flatten()-sims.masked_fill(eye[target],-2.).amax(1)
   losses.append(F.relu(margin(np.array(pc)).detach()-margin(p)-.02))
  gap=torch.cat(losses).mean()
  loss=lid+gap
  loss.backward()
  nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
  opt.step()
  if k in [0,49,249,499]:print(seed,fold,arm,k+1,float(loss.detach()),float(gap.detach()),flush=True)
 h,l=[unit(encode(m.eval(),j,mean,std)) for j in (idx[held],ev)]
 a=ref['embeddings'][fold][held].astype(float)
 b=np.load(f'ref{fold}.npy').astype(float)
 _,z,_,anchor=space(unit(np.c_[a,.5*h]),unit(np.c_[b,.5*l]),u[held],w[held])
 ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
 assert np.isfinite(ans).all()
 with path.with_suffix('.tmp').open('wb') as f:np.save(f,ans)
 path.with_suffix('.tmp').replace(path)
 print('done',path,flush=True)
for seed in (42,43,44):
 for arm in ['K8']:
  for fold in range(3):train(seed,fold,arm)
print('FINISHED')
