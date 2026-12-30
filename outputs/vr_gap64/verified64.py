from core import *
torch.set_num_threads(1)
out=Path('gap64/verified');out.mkdir(exist_ok=True)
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
 # 10 users, 2 words, 2 repetitions. Randomize local word and repeat order.
 ix=np.lexsort((rng.random(jall.shape),w[jall],u[jall]),axis=1).reshape(500,10,2,2)
 flip=rng.integers(2,size=(500,10,1,1))
 ix=np.take_along_axis(ix,np.arange(2)[None,None,:,None]^flip,2)
 ids=np.take_along_axis(jall,ix.reshape(500,40),1).reshape(ix.shape)
 assert (u[ids]==USERS[None,:,None,None]).all()
 assert (w[ids[:,:,:,0]]==w[ids[:,:,:,1]]).all() and (w[ids[:,:,0]]!=w[ids[:,:,1]]).all()
 assert (ids[:,:,:,0]!=ids[:,:,:,1]).all()
 wt=np.ones((500,10))
 if arm!='G2':
  ok=d['mask'].astype(bool)
  assert not ok[held].any()
  values=d['target']
  means=np.empty((10,16,39))
  for i in USERS:
   for l in np.unique(w[~held]):
    means[i-1,l]=values[ok&(u==i)&(w==l)].mean(0)
  y=means[np.arange(10)[None,:,None],w[ids[:,:,:,0]]]
  v=(y[:,:,0]-y[:,:,1])**2
  dist=np.sqrt(.5*(v[:,:,:7].mean(2)+v[:,:,7:].mean(2)))
  assert np.isfinite(dist).all()
  wt=.5+(rankdata(dist,axis=1)-1)/9
  if arm=='G4':
   wt=np.array([np.roll(row,rng.integers(1,10)) for row in wt])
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
  x=F.normalize(z,dim=1)[ix[k]].permute(1,2,0,3)
  assert x.shape==(2,2,10,64)
  support=x.flip(1)
  def scores(t):return x@t.transpose(-1,-2)
  def margin(s):return s.diagonal(dim1=-2,dim2=-1)-s.masked_fill(eye,-2.).amax(-1)
  covered=margin(scores(support)).detach()
  cross=scores(support.flip(0))
  assert cross.shape==(2,2,10,10) and cross.abs().max()<1.0001
  gap=(torch.tensor(wt[k],dtype=z.dtype)*F.relu(covered-margin(cross)-.02)).mean()
  hardest=cross.masked_fill(eye,-2.).topk(3,dim=-1).values
  neg=F.relu(.1+hardest-cross.diagonal(dim1=-2,dim2=-1)[...,None]).mean()
  loss=lid+gap+neg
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
 for arm in ['G2','G3','G4']:
  for fold in range(3):train(seed,fold,arm)
print('FINISHED')
