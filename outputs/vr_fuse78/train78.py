from core import *
torch.set_num_threads(1)
out=Path('fuse78');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()


class Fusion(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.k=k
  if k==1:
   self.weight=nn.Parameter(torch.zeros(128))
  elif k==2:
   self.g=nn.Sequential(nn.Linear(128,16),nn.GELU(),nn.Linear(16,128))
  elif k==3:
   self.l=nn.Linear(64,16,bias=False)
   self.r=nn.Linear(64,16,bias=False)
   self.back=nn.Linear(16,128,bias=False)
  else:
   self.g=nn.Sequential(nn.Linear(320,16),nn.GELU(),nn.Linear(16,128))
 def forward(self,x):
  a,y=x[:,:192],x[:,192:]
  if self.k==1:y=y*(1+.5*self.weight.tanh())
  elif self.k==2:y=y*(1+.5*self.g(y*16).tanh())
  elif self.k==3:
   p,q=y.chunk(2,1)
   y=y+.01*self.back(self.l(p*16)*self.r(q*16))
  else:y=y+.25*y*self.g(x*16).tanh()
  return F.normalize(torch.cat([a,y],1))
def learn(h,v,users,words,k,seed):
 torch.manual_seed(seed)
 model=Fusion(k).double()
 params=list(model.parameters())
 avg=[torch.zeros_like(t) for t in params]
 sq=[torch.zeros_like(t) for t in params]
 x=torch.from_numpy(h)
 same=torch.tensor(users[:,None]==users)
 pos=same & torch.tensor(words[:,None]!=words)
 assert pos.any(1).all()
 for step in range(1,81):
  model.zero_grad()
  z=model(x)
  sim=z@z.T/.1
  loss=(torch.logsumexp(sim.masked_fill(same&~pos,-torch.inf),1)-(sim*pos).sum(1)/pos.sum(1)).mean()+5*(z-x).square().sum(1).mean()
  loss.backward()
  with torch.no_grad():
   for p,m,s in zip(params,avg,sq):
    m.lerp_(p.grad,.1)
    s.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
    p.mul_(1-.003*.01).addcdiv_(m/(1-.9**step),(s/(1-.999**step)).sqrt()+1e-8,value=-.003)
 with torch.no_grad():return model(x).numpy(),model(torch.from_numpy(v)).numpy()
for f in range(3):
 held=np.isin(w,folds[f])
 n=np.load(f'normalization_fold{f}_private.npz')
 assert np.array_equal(n['fit_indices'],idx[~held])
 a=ref['embeddings'][f][held].astype(float)
 scale=.5/np.sqrt(2)
 def feat(name,s):
  if name=='Gap':
   m=ResidualPredictor(64,True)
   m.head[2]=nn.Identity()
   m.load_state_dict(load(f'fusion67/Gap_{s}_{f}.pt'))
  else:
   m=build(s,f,name,None,None,None)
   m.head[2]=nn.Identity()
  return unit(encode(m.eval(),idx[held],n['mean'][None,:,None],n['std'][None,:,None]))
 for seed in (42,43,44):
  g=feat('Gap',seed)
  for arm,name,methods in [('R4','A2',[0,1,2,3,4]),('R6','A1',[6,5,7,8,9])]:
   h=unit(np.c_[a,scale*g,scale*feat(name,seed)])
   with np.load(f'stability74/{arm}_{seed}_{f}.npz') as archive:v=archive['pre']
   for k in methods:
    dst=out/f'H{k}_{seed}_{f}.npy'
    if dst.exists():continue
    tr,te=(h,v) if k in (0,6) else learn(h,v,u[held],w[held],{7:2,8:1,9:3}.get(k,k),seed)
    _,z,_,anchor=space(tr,te,u[held],w[held])
    ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
    assert np.isfinite(ans).all()
    if k in (0,6):
     err=abs(ans-np.load(f'fusion67/{arm}_{seed}_{f}.npy')).max()
     print(seed,f,arm,err,flush=True)
     assert err<1e-6
    with dst.with_suffix('.tmp').open('wb') as fp:np.save(fp,ans)
    dst.with_suffix('.tmp').replace(dst)
print('FINISHED')
