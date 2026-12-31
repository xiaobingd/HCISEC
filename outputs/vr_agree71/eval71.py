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

from scipy.special import expit
from functools import lru_cache
arms=['E0','E1','E2','E3','E4','E5','R9','E0half','R9half','linear','double1','double2','double3']
def ridge(x,y):
 w=np.zeros(x.shape[1])
 pen=np.eye(len(w))*10;pen[0,0]=0
 for _ in range(15):
  p=expit(x@w)
  w-=np.linalg.solve((x.T*(p*(1-p)))@x+pen,x.T@(p-y)+pen@w)
 return w
def run(seed):
 def read(path,name,s=seed):
  return margin(np.mean([np.load(Path(path)/f'{name}_{s}_{f}.npy') for f in range(3)],0))
 g=read(out,'Gap')
 def family(b,a):
  diff=abs(rankdata(a,axis=2)-rankdata(g,axis=2))/9
  conflict=(a>=0)^(g>=0)
  @lru_cache(None)
  def transform(numbers):
   cc=np.array(numbers)
   fit=np.concatenate([cc[(U[cc]==i)&(W[cc]==l)][::2] for i in USERS for l in np.unique(W[cc])])
   lock=np.setdiff1d(cc,fit)
   assert not np.intersect1d(lock,fit).size and len(lock)>0
   output=[]
   for j in range(12 if len(cc)==233 else 1):
    def cols(ids,src):
     imp=U[ids,None]!=USERS
     v=src[j,np.searchsorted(ev,ids)][imp]
     return (src[j]-v.mean())/v.std()
    z,x,y=[cols(cc,v) for v in [b,a,g]]
    d=abs(x-y)
    # smooth high-score gate with a center at the impostor 90th percentile
    gate=expit(4*(z-np.quantile(z[np.searchsorted(ev,cc)][U[cc,None]!=USERS],.9)))
    p,q1,q2=[cols(fit,v) for v in [b,a,g]]
    design=np.stack([np.ones_like(p),p,q1,q2,abs(q1-q2),diff[j],conflict[j]],-1)
    xx=design[np.searchsorted(ev,fit)].reshape(-1,7)
    yy=(U[fit,None]==USERS).astype(float).ravel()
    full=design@ridge(xx,yy)
    linear=design[:,:,:4]@ridge(xx[:,:4],yy)
    scores=[b[j],z-.1*d,z-.5*diff[j],z-.2*d*gate*conflict[j],full,b[j],linear]
    def locked(v,ids):
     neg=v[np.searchsorted(ev,ids)][U[ids,None]!=USERS]
     return v-np.nextafter(np.quantile(neg,.95,method='higher'),np.inf)
    output.append([locked(v,cc if i<4 else lock) for i,v in enumerate(scores)])
   return np.array(output)
  return transform
 first=family(read('fusion67','R4'),read(out,'A2'))
 second=family(read('fusion68','R9'),read(out,'Gap',42+(seed-41)%3))
 def calc(ids,sel,cc):
  j=np.searchsorted(ev,ids)
  x,y=[fun(tuple(cc))[sel,:,j,:] for fun in (first,second)]
  vals=[x[:,k] for k in range(5)]+[y[:,4],y[:,0],x[:,5],y[:,5],x[:,6],y[:,1],y[:,2],y[:,3]]
  def metrics(z):
   rows=[]
   for i in range(10):
    gt=U[ids]==i+1
    m=independent_metrics(gt,z[:,i],0)
    neg=np.sort(z[~gt,i])[::-1]
    rows.append([100*m[k] for k in keys[:5]]+[100*np.mean(z[gt,i]<=neg[int(.05*len(neg))])])
   return rows
  return np.array([metrics(v) for v in vals])
 covered,*other=[calc(test,(np.searchsorted(words,W[test])+r)%11+1,cal) for r in range(11)]
 cross=np.mean(other,0)
 return np.stack([covered,cross,cross-covered,calc(q,np.zeros(len(q),int),cal),np.mean([calc(b,np.zeros(len(b),int),a) for _,a,b in trials[1:]],0)],1)
results=np.stack([run(seed) for seed in (42,43,44)])
report=dict(metrics=keys,conditions=['covered','cross','gap','history','development'],arms={},comparisons={})
data={}
for i,arm in enumerate(arms):
 r=results[:,i]
 data[arm]=r
 report['arms'][arm]=dict(mean=r.mean((0,2)).tolist(),user=r.mean(0).tolist(),seed=r.mean(2).tolist())
 print(arm,r.mean((0,2))[1].round(4))
ix=np.random.default_rng(71).integers(0,10,(10000,10))
for a,b in [(k,'E0') for k in arms[1:6]]+[('E4','E0half'),('E5','R9half'),('E4','linear')]:
 d=data[a]-data[b]
 y=d.mean(0)
 ci=np.quantile(y[:,ix].mean(2),[.025,.975],axis=1)
 report['comparisons'][a+'-'+b]=dict(lo=ci[0].tolist(),hi=ci[1].tolist(),joint_seeds=int(((d.mean(2)[:,1,:2]<0).all(1)&(d.mean(2)[:,2,3]<0)).sum()))

(out/'result.json').write_text(json.dumps(report,allow_nan=False))