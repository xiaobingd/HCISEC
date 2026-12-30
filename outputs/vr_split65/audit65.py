"""P0 out-of-fold ACC, training words only."""
from core import *
rng=np.random.default_rng(650)
X=[];Y=[];A=[];N=[]
for f,ws in enumerate(folds):
 r=unit(ref['embeddings'][f].astype(float))
 d=np.load(f't_42_{(f+1)%3}.npz')
 assert np.array_equal(idx,d['indices'])
 valid=d['mask'].astype(bool)
 T=d['target']
 cells=[[np.flatnonzero((w==l)&(u==i)) for i in USERS] for l in ws]
 for row in cells:
  for j in row:
   j[:]=j[np.argsort(O[idx[j]])]
   assert len(j)>=3
 templates=np.array([[r[j[0]] for j in row] for row in cells])
 def scores(i,l,part):
  z=np.array([r[j[1+part::2]].mean(0)@templates[l].T for j in cells[i]])
  return z-np.stack([np.delete(z,k,1).max(1) for k in range(10)],1)
 for part in range(2):
  for i in range(4):
   for l in range(4):
    if i==l:continue
    s,c=scores(i,i,part),scores(i,l,part)
    b,h=scores(i,i,1-part),scores(i,l,1-part)
    N.append(c[~np.eye(10,dtype=bool)])
    X.append(np.stack([s.diagonal(),c.diagonal(),(templates[i]*templates[l]).sum(1),np.sort(c,axis=1)[:,-2]],1))
    Y.append(np.stack([b.diagonal(),h.diagonal()],1))
    def acoustic(j):
     a=np.r_[j[0],j[1+part::2]]
     return T[a[valid[a]]].mean(0)
    v=(np.array(list(map(acoustic,cells[i])))-np.array(list(map(acoustic,cells[l]))))**2
    A.append(np.sqrt(.5*(v[:,:7].mean(1)+v[:,7:].mean(1))))
X,Y,A,N=map(np.array,(X,Y,A,N))
assert np.isfinite(A).all()
def evaluate(extra):
 x=X if extra is None else np.concatenate([X,extra[:,:,None]],2)
 results=[]
 for f in range(3):
  test=np.arange(len(x))//24==f
  tau=np.nextafter(np.quantile(N[~test],.95,method='higher'),np.inf)
  s,t=Y.transpose(2,0,1)
  y=np.stack([s-t,((s>=tau)&(t<tau)).astype(float)],2)
  m=x[~test].mean((0,1));z=(x-m)/x[~test].std((0,1)).clip(1e-8)
  fit=z[~test].reshape(-1,z.shape[2]);mu=y[~test].mean((0,1))
  beta=np.linalg.solve(fit.T@fit+10*np.eye(fit.shape[1]),fit.T@(y[~test].reshape(-1,2)-mu))
  pred=z[test]@beta+mu
  pred[:,:,1]=pred[:,:,1].clip(0,1)
  results.append(((pred-y[test])**2).mean(0))
 return np.array(results)
base=evaluate(None)
real=evaluate(A)
report={}
for k,arr in [('H0',base),('H1',real),('H2',None),('H3',None)]:
 if arr is None:
  null=[]
  for _ in range(499):
   perm=rng.permutation(10)
   while (perm==np.arange(10)).any():perm=rng.permutation(10)
   null.append(evaluate(A[:,perm] if k=='H2' else rng.permutation(A.ravel()).reshape(A.shape)))
  arr=np.mean(null,0)
 report[k]=dict(mean=arr.mean((0,1)).tolist(),fold=arr.mean(1).tolist(),user=arr.mean(0).tolist(),gain_pct=((1-arr.mean((0,1))/base.mean((0,1)))*100).tolist())
 if k.startswith(('H2','H3')):report[k]['fraction_as_good']=(np.mean(np.array(null).mean((1,2))<=real.mean((0,1)),0)).tolist()
 print(k,report[k]['gain_pct'],report[k].get('fraction_as_good'))
print('fold',100*(1-real.mean(1)/base.mean(1)))
Path('split65/audit.json').write_text(json.dumps(report,allow_nan=False))
