import numpy as np,json
from pathlib import Path
from sklearn.metrics import roc_curve
out=Path(__file__).resolve().parent
u=[];r=[]
for j in range(1,11):
    with np.load(out/f'private{j}.npz') as d:
        r.extend(d['r']);u.extend([j]*len(d['r']))
u=np.array(u);r=np.array(r)
cal=(r>=3)&(r<5);q=r>=5
def stats(s,who,calmask,testmask,bal=False):
    neg=s[calmask&~who];pos=s[calmask&who]
    def criterion(t):
        a=(neg>t).mean();b=(pos<=t).mean()
        return max(a,b),a+b,a
    cut=min(np.unique(np.r_[-np.inf,neg,pos]),key=criterion) if bal else np.quantile(neg,.95,method='higher')
    fp,tp,_=roc_curve(who[testmask],s[testmask],drop_intermediate=False)
    return [int((s[testmask&~who]>cut).sum()),int((s[testmask&who]<=cut).sum()),round(float(np.interp(0,fp+tp-1,fp)),6)]
def zscore(v,m):
    return (v-v[m].mean(0))/np.maximum(v[m].std(0),1e-8)
def dual(z):
    return .75*z[:,0]+.125*(z[:,1]+z[:,2])


zs=[];errs=[]
for j in range(1,6):
    with np.load(out/'relative23_private'/f'T3_{j}.npz') as d:
        zs.append(d['z']);errs.append(d['err'])
res={}
for i,z in enumerate(zs):
    who=u==i+1
    assert sum(q&who)==120 and sum(q&~who)==1080
    bg=cal&~who
    rel=zscore(np.delete(np.stack(errs),i,axis=0).min(0)-errs[i],bg)
    res[f'U{i+1:02d}']={k:stats(v,who,cal,q,True) for k,v in dict(ACC=z[:,0],dual=dual(z),dualMin5=zscore(dual(z),bg)+.1*rel).items()}
print(json.dumps(res))