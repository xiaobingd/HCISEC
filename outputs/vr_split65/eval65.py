from core import *
torch.set_num_threads(1)
out=Path('split65');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()
keys=['FAR','FRR','HTER','EER','AUC','FRR@5']
def score(s):
 s=s-np.stack([np.delete(s,j,axis=2).max(2) for j in range(10)],2)
 def calc(ids,sel,cc):
  mask=U[cc,None]!=USERS
  tau=np.array([np.nextafter(np.quantile(b[mask],.95,method='higher'),np.inf) for b in s[:,np.searchsorted(ev,cc)]])
  z=s[sel,np.searchsorted(ev,ids)]-tau[sel,None]
  rows=[]
  for j in range(10):
   y=U[ids]==j+1
   m=independent_metrics(y,z[:,j],0)
   neg=np.sort(z[~y,j])[::-1]
   rows.append([100*m[k] for k in keys[:5]]+[100*np.mean(z[y,j]<=neg[int(.05*len(neg))])])
  return np.array(rows)
 covered,*other=[calc(test,(np.searchsorted(words,W[test])+r)%11+1,cal) for r in range(11)]
 cross=np.mean(other,0)
 return np.stack([covered,cross,cross-covered,calc(q,np.zeros(len(q),int),cal),np.mean([calc(b,np.zeros(len(b),int),a) for _,a,b in trials[1:]],0)])
data={};report=dict(metrics=keys,conditions=['covered','cross','gap','history','development'],arms={},comparisons={})
for arm in ['G0','Gap','Top3','G2']:
 def read(seed,f):
  if arm=='G0':return np.load(f'paired53/A1_{seed}_{f}.npy')
  if arm=='G1':return np.load(f'paired47/{seed}_{f}.npy')[1]
  return np.load((Path('gap64/verified') if arm=='G2' else out)/f'{arm}_{seed}_{f}.npy')
 r=np.stack([score(np.mean([read(seed,f) for f in range(3)],0)) for seed in (42,43,44)])
 assert r.shape==(3,5,10,6)
 data[arm]=r
 report['arms'][arm]=dict(mean=r.mean((0,2)).tolist(),user=r.mean(0).tolist(),seed=r.mean(2).tolist())
 print(arm,r.mean((0,2)).round(4),flush=True)
ix=np.random.default_rng(64).integers(0,10,(10000,10))
for a,b in [('Gap','G0'),('Top3','G0'),('G2','Gap'),('G2','Top3'),('Gap','Top3')]:
 d=data[a]-data[b]
 y=d.mean(0)
 ci=np.quantile(y[:,ix].mean(2),[.025,.975],axis=1)
 report['comparisons'][a+'-'+b]=dict(lo=ci[0].tolist(),hi=ci[1].tolist(),joint_seeds=int(((d.mean(2)[:,1,:2]<0).all(1)&(d.mean(2)[:,2,3]<0)).sum()))
(out/'result.json').write_text(json.dumps(report,allow_nan=False))
