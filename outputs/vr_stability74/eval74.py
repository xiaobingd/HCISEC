from core import *
torch.set_num_threads(1)
out=Path('stability74');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()


from itertools import permutations
from scipy.stats import spearmanr
gt=U[test,None]==USERS
j=np.searchsorted(ev,test)
wi=np.searchsorted(words,W[test])
def person(x):
 return np.stack([x[gt[:,i]].mean(0) for i in range(10)])
def centered(v):
 return unit(v-v[same.ravel()].mean(0))
def geo(v):
 prot=unit(v[same].mean(2))
 sim=np.einsum('qd,wud->qwu',v[j],prot)
 own=sim[np.arange(len(j)),wi,U[test]-1]
 t=sim[np.arange(len(j))[:,None],(wi[:,None]+np.arange(1,11))%11]
 a=t[np.arange(len(j)),:,U[test]-1]
 b=np.where(gt[:,None,:],-np.inf,t).max(2)
 c=(t.sum(2)-a)/9
 return person(np.stack([own,a.mean(1),own-a.mean(1),c.mean(1),b.mean(1),(a-b).mean(1)],1))
def scores(x):
 h=np.stack([np.delete(x,i,2).max(2) for i in range(10)],2)
 neg=(x-h)[:,np.searchsorted(ev,cal)][:,U[cal,None]!=USERS]
 th=np.nextafter(np.quantile(neg,.95,axis=1,method='higher'),np.inf)
 k=(wi[None,:]+np.arange(1,11)[:,None])%11+1
 sigma=neg.std(1)[k]
 return np.stack([x[k,j],-h[k,j],-np.broadcast_to(th[k][...,None],(10,len(j),10))]),sigma
def rates(err):
 return np.stack([np.stack([err[:,mask[:,i],i].mean()*100 for i in range(10)]) for mask in (~gt,gt)],1)
def wrong(s):
 return (s.sum(0)>=0)!=gt
def seedcalc(seed):
 row={}
 for arm in ['R6','R4']:
  geom=[]
  for f in range(3):
   with np.load(out/f'{arm}_{seed}_{f}.npz') as z:
    geom.append(np.stack([geo(z[key]) for key in ('branch','pre','post')]+[geo(centered(z['post']))],1))
  s,sigma=scores(np.mean([np.load(f'fusion67/{arm}_{seed}_{f}.npy') for f in range(3)],0))
  measures=[]
  for n in range(10):
   parts=[]
   for i in range(10):
    y=gt[:,i]
    z=s.sum(0)[n,:,i]/sigma[n]
    m=independent_metrics(y,s.sum(0)[n,:,i],0)
    parts.append([100*m['EER'],100*m['AUC'],np.quantile(z[y],.05),np.quantile(z[~y],.95)])
   measures.append(parts)
  row[arm+'_roc']=np.mean(measures,0)
  row[arm]=s
  row[arm+'_geom']=np.mean(geom,0)
  row[arm+'_rates']=rates(wrong(s))
  row[arm+'_score']=person(np.stack([x[:,gt].mean(0) for x in s]+[s.sum(0)[:,gt].mean(0)],1))
 a,b=row.pop('R6'),row.pop('R4')
 row['R4_at_R6']=rates(wrong(np.stack([b[0],b[1],a[2]])))
 row['R6_at_R4']=rates(wrong(np.stack([a[0],a[1],b[2]])))
 row['fixed']=rates(wrong(a)&~wrong(b))
 row['new']=rates(~wrong(a)&wrong(b))
 for i,n in enumerate(['claim','rival','threshold']):
  row[n]=np.zeros((10,2))
 for order in permutations(range(3)):
  t=a.copy()
  for i in order:
   before=rates(wrong(t))
   t[i]=b[i]
   row[['claim','rival','threshold'][i]]+=(rates(wrong(t))-before)/6
 assert np.allclose(row['claim']+row['rival']+row['threshold'],row['R4_rates']-row['R6_rates'])
 return row
rows=[seedcalc(s) for s in (42,43,44)]
data={k:np.stack([v[k] for v in rows]) for k in rows[0]}
res=dict(roc=['EER','AUC','genuine_p05','impostor_p95'],geometry=['same','cross','same-cross','other_mean','hardest','margin'],spaces=['branch','pre','post','post_centered'],rates=['FAR','FRR'],score=['own','negative rival','negative threshold','net'],summary={})
for k,v in data.items():
 res['summary'][k]=dict(mean=v.mean((0,1)).tolist(),user=v.mean(0).tolist(),seed=v.mean(1).tolist())
 print(k,v.mean((0,1)).round(6))
assert np.allclose(data['R4_rates'].mean((0,1)),[4.286,3.880],atol=.001)
assert np.allclose(data['R6_rates'].mean((0,1)),[4.445,4.335],atol=.001)
dg=(data['R4_geom']-data['R6_geom']).mean(0)
gain=(data['R6_rates']-data['R4_rates']).mean(0)
ix=np.random.default_rng(74).integers(0,10,(10000,10))
for k,x in [('geometry_delta',dg),('gain',gain)]:
 res[k]=dict(ci=np.quantile(x[ix].mean(1),[.025,.975],axis=0).tolist(),positive=(x>0).sum(0).tolist())
res['rho']=[[spearmanr(dg[:,2,k],y).statistic for y in gain.T] for k in (1,5)]
print(res['rho'])
(out/'result.json').write_text(json.dumps(res,allow_nan=False))
