from core import *
import itertools
arms=['A1','A2','A3','A4']
seeds=[42,43,44]
keys=['FAR','FRR','HTER','EER','AUC']
def read(arm):
    return np.array([np.mean([np.load(f'{arm}_{s}_{f}.npy') for f in range(3)],0) for s in seeds])
def evaluate(raw,p,a,b):
    weight,center,blend=p
    k=1
    if weight!=1:raw=base+weight*(raw-base)
    s=raw.mean(0) if blend else raw
    comp=np.stack([np.sort(np.delete(s,i,-1),axis=-1)[...,-k:].mean(-1) for i in range(10)],-1)
    results=[]
    for z in np.reshape(s-comp,(-1,len(ev),10)):
        ca=z[np.searchsorted(ev,a)]
        mask=U[a,None]!=USERS
        shift=center*np.array([ca[mask[:,i],i].mean() for i in range(10)])
        tau=np.nextafter(np.quantile((ca-shift)[mask],.95,method='higher'),np.inf)
        q=z[np.searchsorted(ev,b)]-shift
        results.append([[v[key] for key in keys] for i in range(10) for v in [independent_metrics(U[b]==i+1,q[:,i],tau)]])
    return np.mean(results,0)*100
def allsets(x,p,tt):return np.mean([evaluate(x,p,a,b) for _,a,b in tt],0)
base=read('A0').mean(0)
grid=list(itertools.product([1,.5,.75,1.25,1.5],[0,.25],[0,1]))
x,y=map(read,arms[:2])
for arm in arms[:2]:
    for seed,r in zip(seeds,read(arm)):
        ref0=np.load(f'study28/{arm}_{seed}.npy')[-1]*100
        check=np.stack([allsets(r[None],grid[0],tt) for tt in [trials[:1],trials[1:]]])
        assert np.allclose(check,ref0,atol=1e-6)
def select(tt):
    orig=allsets(x,grid[0],tt).mean(0)[:2]
    def risk(p):
        i,j=[allsets(z,p,tt).mean(0)[:2] for z in [x,y]]
        return max(j-np.minimum(i,orig)),j.mean()
    return min(grid,key=risk)
choice=select(trials[1:])
print('locked',choice,flush=True)
nested=[]
for k in dev:
    rest=np.setdiff1d(dev,k)
    tt=[('in',np.flatnonzero(np.isin(W,rest)&(W!=j)),np.flatnonzero(W==j)) for j in rest]
    nested.append(select(tt))
print('nested',nested,flush=True)
result={}
for arm in arms:
    t=read(arm)
    for name,p in [('old',grid[0]),('selected',choice)]:
        result[arm+name]=[allsets(t,p,tt) for tt in [trials[1:],trials[:1]]]
    result[arm+'nested']=[np.mean([evaluate(t,p,a,b) for p,(_,a,b) in zip(nested,trials[1:])],0)]
for k,l in result.items():
    for a in l:print(k,a.mean(0).round(4))
Path('weight42.json').write_text(json.dumps(dict(choice=choice,nested=nested,users=result),default=lambda a:a.round(5).tolist(),separators=(',',':')))
