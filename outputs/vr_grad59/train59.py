"""Run in authorized A1/A2 cache with core.py and training-only labels57.npz."""
from core import *
import os,gc
torch.set_num_threads(1)
out=Path('grad59');out.mkdir(exist_ok=True)
lab=np.load('labels57.npz')
assert np.array_equal(lab['idx'],idx)
assert len(idx)==621 and V[idx].all()
def one(seed,fold,arm):
 path=out/f'{arm}_{seed}_{fold}.npy'
 if path.exists():return
 held=np.isin(w,folds[fold])
 n=np.load(f'normalization_fold{fold}_private.npz')
 d=np.load(f't_{seed}_{fold}.npz')
 assert np.array_equal(d['indices'],idx) and np.array_equal(n['fit_indices'],idx[~held])
 mean,std=n['mean'][None,:,None],n['std'][None,:,None]
 ok=d['mask'];batches=d['batches']
 assert not held[ok].any() and not held[batches].any() and batches.shape==(500,40)
 y=lab['Y'][:,:,1:].copy()
 y[~ok]=np.nan
 mask=np.isfinite(y)
 y=(y-np.nanmean(y,(0,1)))/np.nanstd(y,(0,1))
 local=torch.tensor(np.nan_to_num(y));mask=torch.tensor(mask)
 assert mask.sum((0,1)).min()>5000 and not mask[held].any()
 target=torch.tensor(d['target'])
 torch.manual_seed(seed)
 m=ResidualPredictor(64,True)
 head=nn.Parameter(torch.randn(10,64))
 aux=nn.Conv1d(64,2,1)
 params=[*m.parameters(),head,*aux.parameters()]
 opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
 cache={}
 def hook(module,inp,value):cache['h']=value
 def pre(module,inp):cache['z']=inp[0]
 handles=[m.merge.register_forward_hook(hook),m.head[2].register_forward_pre_hook(pre)]
 shared=[p for name,p in m.named_parameters() if not name.startswith('head.2.')]
 stats=[]
 start=time.time()
 for step,j in enumerate(batches,1):
  opt.zero_grad()
  pred=m(torch.from_numpy((raw[idx[j]]-mean)/std),torch.from_numpy(V[idx[j]]))
  ident=identity_loss(cache.pop('z'),head,torch.tensor(u[j]).long(),torch.tensor(w[j]).long())
  p,t=pred[ok[j]],target[j][ok[j]]
  glob=.5*(F.huber_loss(p[:,:7],t[:,:7])+F.huber_loss(p[:,7:],t[:,7:]))
  fr=aux(cache.pop('h')).transpose(1,2)
  loc=((F.huber_loss(fr,local[j],reduction='none')*mask[j]).sum((0,1))/mask[j].sum((0,1)).clamp_min(1)).mean()
  # Protect CE+SupCon on shared parameters. Private heads retain their own gradients.
  ig=torch.autograd.grad(ident,shared+[head],retain_graph=True)
  (glob+.5*loc).backward()
  head.grad=ig[-1]
  vi=torch.cat([v.flatten() for v in ig[:-1]]).double()
  va=torch.cat([p.grad.flatten() for p in shared]).double()
  dot=va@vi
  denom=vi.square().sum().clamp_min(1e-24)
  coeff=float(dot.clamp_max(0)/denom)
  adj=va-coeff*vi
  def cos(a):return float((a@vi)/(a.norm()*vi.norm()).clamp_min(1e-24))
  assert cos(adj)>=-1e-7
  stats.append([cos(va),cos(adj),float(adj.norm()/va.norm().clamp_min(1e-24)),float((vi+adj).norm())])
  for par,gi in zip(shared,ig[:-1]):
   par.grad.add_(gi,alpha=1-coeff)
  if step==1:
   torch.testing.assert_close(torch.cat([v.grad.flatten() for v in shared]).double(),vi+adj,atol=1e-6,rtol=1e-4)
  nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
  opt.step()
  if step in [1,20,100,250,500]:print(seed,fold,arm,step,round(time.time()-start,2),*[round(float(v.detach()),5) for v in (ident,glob,loc)],flush=True)
 stat=np.array(stats)
 info=dict(negative=int((stat[:,0]<0).sum()),after_negative=int((stat[:,1]<-1e-7).sum()),mean=stat.mean(0).tolist(),blocks=stat.reshape(5,100,4).mean(1).tolist(),clip_steps=int((stat[:,3]>1).sum()))
 path.with_suffix('.json').write_text(json.dumps(info))
 print('gradient',info,flush=True)
 for handle in handles:handle.remove()
 torch.save(dict(model=m.state_dict(),aux=aux.state_dict(),head=head.detach()),path.with_suffix('.pt'))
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
 for arm in ['Protect']:
  for fold in range(3):
   one(seed,fold,arm);gc.collect()
print('FINISHED',flush=True)
