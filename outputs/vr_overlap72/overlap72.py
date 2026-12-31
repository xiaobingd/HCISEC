from core import *
torch.set_num_threads(1)
out=Path('agree71');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()
keys=['FAR','FRR','HTER','EER','AUC','FRR@5']
def margin(s):
 return s-np.stack([np.delete(s,j,axis=2).max(2) for j in range(10)],2)


from functools import lru_cache
names='R4 Audio Gap A_only_error G_only_error shared_error oracle_AG oracle_all fix_A_only fix_G_only fix_both new_A new_G majority weak_switch'.split()
def run(seed):
 def read(path,name):
  return margin(np.mean([np.load(Path(path)/f'{name}_{seed}_{f}.npy') for f in range(3)],0))
 raw=[read('fusion67','R4'),read(out,'A2'),read(out,'Gap')]
 @lru_cache(None)
 def lock(cc):
  ids=np.array(cc)
  vals=[]
  for src in raw:
   imp=src[:,np.searchsorted(ev,ids)][:,U[ids,None]!=USERS]
   t=np.nextafter(np.quantile(imp,.95,axis=1,method='higher'),np.inf)
   vals.append((src-t[:,None,None])/imp.std(1)[:,None,None])
  return np.stack(vals)
 def calc(ids,sel,cc):
  assert not np.intersect1d(ids,cc).size
  z=lock(tuple(cc))[:,sel,np.searchsorted(ev,ids),:]
  assert z.shape==(3,len(ids),10),z.shape
  gt=U[ids,None]==USERS
  r,a,g=(z>=0)!=gt
  maj=(r&a)|(r&g)|(a&g)
  masks=np.stack([r,a,g,a&~g,g&~a,a&g,a&g,r&a&g,r&~a&g,r&a&~g,r&~a&~g,~r&a,~r&g,maj,np.where(abs(z[0])<.25,maj,r)])
  assert np.all(r==np.sum(masks[[7,8,9,10]],0))
  return np.stack([np.stack([masks[:,m[:,i],i].mean(1)*100 for i in range(10)],1) for m in (~gt,gt)],-1)
 cross=np.mean([calc(test,(np.searchsorted(words,W[test])+r)%11+1,cal) for r in range(1,11)],0)
 return np.stack([cross,calc(q,0,cal),np.mean([calc(b,0,a) for _,a,b in trials[1:]],0)])
x=np.stack([run(s) for s in (42,43,44)])
assert np.allclose(x[:,0,0].mean((0,1)),[4.286,3.880],atol=.001)
res=dict(conditions=['cross','history','dev'],metrics=['FAR','FRR'],arms={})
for i,n in enumerate(names):
 v=x[:,:,i]
 res['arms'][n]=dict(mean=v.mean((0,2)).tolist(),user=v.mean(0).tolist(),seed=v.mean(2).tolist())
 print(n,v.mean((0,2)).round(3).ravel())
Path('overlap72').mkdir(exist_ok=True)
Path('overlap72/result.json').write_text(json.dumps(res,allow_nan=False))
