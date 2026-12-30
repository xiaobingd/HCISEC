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

import itertools
weights=[0,.2,.35,.5,.65,.8,1]
def mix(a,g,t,p):
 return unit(np.c_[a,.5*np.sqrt(1-p)*g,.5*np.sqrt(p)*t])
scores=[]
for f in range(3):
 held=np.isin(w,folds[f])
 n=np.load(f'normalization_fold{f}_private.npz')
 assert np.array_equal(n['fit_indices'],idx[~held])
 model=IdentityEncoder(8)
 state=load(f'reference_fold{f}_private.pt')
 assert set(state['fit_words'])==set(w[~held])
 model.load_state_dict(state['model'])
 a=unit(encode(model.eval(),idx,n['mean'][None,:,None],n['std'][None,:,None]))
 assert np.allclose(a[held],ref['embeddings'][f][held],atol=1e-5) or np.allclose(a[held],unit(ref['embeddings'][f][held]),atol=1e-5)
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
   cache[name,s]=unit(encode(m.eval(),idx,n['mean'][None,:,None],n['std'][None,:,None]))
  return cache[name,s]

 fold=[]
 for seed in [42,43,44]:
  g,t=features('Gap',seed),features('A2',seed)
  np.savez(out/f'fit_{seed}_{f}.npz',a=a[held],g=g[held],t=t[held])
  row=[]
  for p in weights:
   x=mix(a,g,t,p)
   rates=[]
   for rot in (1,2):
    anchors=np.isin(w,folds[(f+rot)%3])
    _,z,_,anc=space(x[anchors],x,u[anchors],w[anchors])
    for ca,te in itertools.permutations(folds[f],2):
     gal=folds[(f+3-rot)%3][:2]+[l for l in folds[f] if l not in [ca,te]]
     assert len(set(gal))==4 and not set(gal)&{ca,te}
     ii=np.array([[np.flatnonzero((u==i)&(w==l))[:2] for l in gal] for i in USERS])
     r=np.column_stack([dual_column(z,ii[j],anc[j]) for j in range(10)])
     r-=np.stack([np.delete(r,j,1).max(1) for j in range(10)],1)
     tau=np.nextafter(np.quantile(r[(w==ca)[:,None]&(u[:,None]!=USERS)],.95,method='higher'),np.inf)
     y=u[w==te,None]==USERS
     ok=r[w==te]>=tau
     rates.append([((ok&~y).sum(0)/(~y).sum(0)).mean(),((~ok&y).sum(0)/y.sum(0)).mean()])
   row.append(np.mean(rates,0)*100)
  fold.append(row)
  print(f,seed,flush=True)
 scores.append(fold)
v=np.array(scores)
mean=v.mean((0,1))
winner=min(range(7),key=lambda k:(mean[k].mean(),max(mean[k]),abs(k-3)))
(out/'lock.json').write_text(json.dumps(dict(weights=weights,selected=winner,mean=mean.tolist(),fold_seed=v.tolist())))
print('LOCKED',winner,mean)
