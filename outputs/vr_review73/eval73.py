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

from scipy.special import expit
names='R4 AudioReview GapRescue Both A1Review A1Gap R6 R6_A1Gap'.split()
def run(seed):
 def read(path,name):
  return margin(np.mean([np.load(Path(path)/f'{name}_{seed}_{f}.npy') for f in range(3)],0))
 raw=np.stack([read('fusion67','R4'),read(out,'A2'),read(out,'Gap'),read('review73','A1'),read('fusion67','R6')])
 @lru_cache(None)
 def fit(cc,j):
  ids=np.array(cc)
  scores=raw[:,j]
  def norm(rows):
   imp=scores[:,np.searchsorted(ev,rows)][:,U[rows,None]!=USERS]
   t=np.nextafter(np.quantile(imp,.95,axis=1,method='higher'),np.inf)
   return (scores-t[:,None,None])/imp.std(1)[:,None,None]
  z=norm(ids)
  oof=np.empty((5,len(ids),10))
  for w0 in np.unique(W[ids]):
   valid=W[ids]==w0
   oof[:,valid]=norm(ids[~valid])[:,np.searchsorted(ev,ids[valid])]
  y=U[ids,None]==USERS
  def gate(b,h,accept):
   def features(v):
    return np.stack([np.ones_like(v[b]),v[b],v[h]],-1)
   sel=(oof[b]>=0)==accept
   X=features(oof)[sel]
   Y=y[sel].astype(float)
   beta=np.zeros(3)
   penalty=np.diag([0.,5.,5.])
   for _ in range(20):
    prob=expit(X@beta)
    beta-=np.linalg.solve((X.T*(prob*(1-prob)))@X+penalty,X.T@(prob-Y)+penalty@beta)
   # Posterior odds threshold 1:9 for equal FAR and FRR cost
   choice=features(z)@beta>=-np.log(9)
   return (choice!=accept)&((z[h]>=0)!=accept)&((z[b]>=0)==accept)
  r,a,g,c,p=z>=0
  veto=gate(0,1,True)
  rescue=gate(0,2,False)
  acc=gate(0,3,True)
  return np.stack([r,r^veto,r^rescue,r^veto^rescue,r^acc,r^acc^rescue,p,p^gate(4,3,True)^gate(4,2,False)])
 def calc(ids,sel,cc):
  assert not np.intersect1d(ids,cc).size
  gt=U[ids,None]==USERS
  masks=np.zeros((len(names),len(ids),10),bool)
  sel=np.broadcast_to(sel,len(ids))
  for j in np.unique(sel):
   m=sel==j
   masks[:,m]=fit(tuple(cc),j)[:,np.searchsorted(ev,ids[m])]
  masks=masks!=gt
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
Path('review73').mkdir(exist_ok=True)
Path('review73/result.json').write_text(json.dumps(res,allow_nan=False))
