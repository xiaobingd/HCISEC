from core import *
torch.set_num_threads(1)
out=Path('fusion68');out.mkdir(exist_ok=True)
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
flags={}
def score(s):
 flags[arm,seed]=[]
 def calc(ids,sel,cc):
  mask=U[cc,None]!=USERS
  tau=np.array([np.nextafter(np.quantile(b[mask],.95,method='higher'),np.inf) for b in s[:,np.searchsorted(ev,cc)]])
  z=s[sel,np.searchsorted(ev,ids)]-tau[sel,None]
  if len(ids)==427 and sel[0]!=np.searchsorted(words,W[test[0]])+1:
   flags[arm,seed].append(z>=0)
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
def rawscore(arm,seed):
 def read(f):
  if arm=='R0':return np.load(f'paired53/A1_{seed}_{f}.npy')
  if arm=='R1':return np.load(f'paired47/{seed}_{f}.npy')[1]
  if arm=='R2':return np.load(f'split65/Gap_{seed}_{f}.npy')
  if arm=='wrong':return np.load(f'paired53/A4_{seed}_{f}.npy')
  return np.load((out if arm in ['R7','R8','R9'] else Path('fusion67'))/f'{arm}_{seed}_{f}.npy')
 return margin(np.mean([read(f) for f in range(3)],0))
for arm in ['R0','R1','R2','R3','R4','R5','R6','R7','R8','R9']:
 values=[]
 for seed in (42,43,44):
  second={'R3':'R1','S5':'wrong','S6':'R0'}.get(arm)
  z=(rawscore('R2',seed)+rawscore(second,seed))/2 if second else rawscore(arm,seed)
  values.append(score(z))
 r=np.stack(values)
 assert r.shape==(3,5,10,6)
 data[arm]=r
 report['arms'][arm]=dict(mean=r.mean((0,2)).tolist(),user=r.mean(0).tolist(),seed=r.mean(2).tolist())
 print(arm,r.mean((0,2)).round(4),flush=True)
ix=np.random.default_rng(64).integers(0,10,(10000,10))
truth=U[test,None]==USERS
report['errors']={}
for a,b in [('R4',k) for k in ['R2','R5','R6','R7','R8','R9']]:
 def bad(k):return np.stack([flags[k,i] for i in (42,43,44)])!=truth
 x1,x2=bad(a),bad(b)
 assert x1.shape==(3,10,427,10)
 report['errors'][a+'-'+b]=[[float(v[:,:,ms].sum(2).mean()) for v in [x1&~x2,x2&~x1,x1&x2]] for ms in [truth,~truth]]
 d=data[a]-data[b]
 y=d.mean(0)
 ci=np.quantile(y[:,ix].mean(2),[.025,.975],axis=1)
 report['comparisons'][a+'-'+b]=dict(lo=ci[0].tolist(),hi=ci[1].tolist(),joint_seeds=int(((d.mean(2)[:,1,:2]<0).all(1)&(d.mean(2)[:,2,3]<0)).sum()))

from scipy.stats import spearmanr
rel=np.mean([np.load(out/f'rel_{s}_{f}.npy') for s in (42,43,44) for f in range(3)],0)
rng=np.random.default_rng(68)
perm=np.array([rng.permutation(10) for _ in range(9999)])
report['reliability']={}
for stage in (1,3,4):
 vals=rel[:,1:].mean(1) if stage==1 else rel[:,0]
 for baseline,control in [('R6',2),('R2',1)]:
  gain=(data[baseline]-data['R4']).mean(0)[stage,:,2]
  for k in [0,1]:
   x=vals[0,:,k]-vals[control,:,k]
   def center(v):
    z=rankdata(v)-5.5
    return z/np.linalg.norm(z)
   rho=center(x)@center(gain)
   null=center(x)[perm]@center(gain)
   p=(1+(abs(null)>=abs(rho)-1e-10).sum())/10000
   loo=[spearmanr(np.delete(x,j),np.delete(gain,j)).statistic for j in range(10)]
   report['reliability'][f'{stage}_{baseline}_{k}']=[rho,p,min(loo),max(loo)]
(out/'result.json').write_text(json.dumps(report,allow_nan=False))
