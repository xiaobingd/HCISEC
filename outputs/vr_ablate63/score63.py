"""Rescore all folds with separate thresholds for each arm and seed."""
from core import *
from pathlib import Path
import json
import numpy as np
folder=Path('ablate63')
keys=['FAR','FRR','HTER','EER','AUC']
def evaluate(s,ac,b):
    c=s[np.searchsorted(ev,ac)]
    tau=np.nextafter(np.quantile(c[U[ac,None]!=USERS],.95,method='higher'),np.inf)
    y=U[b,None]==USERS
    z=s[np.searchsorted(ev,b)]
    m=[independent_metrics(y[:,j],z[:,j],tau) for j in range(10)]
    return np.array([[v[k]*100 for k in keys] for v in m]),z>=tau
rows={};flags={}
for arm in ['A1','A2','F2','F3','F4','F5','F6','R4','R2','R1','R16']:
    for seed in (42,43,44):
        s=np.mean([np.load((Path('.') if arm.startswith('A') else folder)/f'{arm}_{seed}_{f}.npy') for f in range(3)],axis=0)
        assert s.shape==(len(ev),10) and np.isfinite(s).all()
        c=np.stack([np.delete(s,j,1).max(1) for j in range(10)],1)
        for v in [s-c]:
            res=[evaluate(v,a,b) for _,a,b in trials]
            k={'A1':'F0','A2':'F1'}.get(arm,arm)
            rows.setdefault(k,[]).append([res[0][0],np.mean([v[0] for v in res[1:]],0)])
            flags.setdefault(k,[]).append(res[0][1])
agg=dict(metrics_pct=keys,sets=['historical','development'],arms={},comparisons={})
for k,value in rows.items():
    z=np.array(value)
    assert z.shape==(3,2,10,5)
    rows[k]=z
    agg['arms'][k]=dict(mean=z.mean((0,2)).tolist(),seed=z.mean(2).tolist(),user=z.mean(0).tolist())
    print(k,z.mean((0,2)).round(4))

ix=np.random.default_rng(63).integers(0,10,(10000,10))
for arm,ctrl in zip(['F1','F2','F3','F4','F5','F6'],['F0','R4','R2','R1','R16','R16']):
    for base in ([ctrl] if arm=='F1' else ['F1',ctrl]):
        d=rows[arm][:,:,:,:2]-rows[base][:,:,:,:2]
        ci=np.quantile(d.mean(0)[:,ix,:].mean(2),[.025,.975],axis=1)
        agg['comparisons'][arm+'-'+base]=dict(delta=d.mean((0,2)).tolist(),lo=ci[0].tolist(),hi=ci[1].tolist(),both_higher=(d.mean(2)>1e-9).all(2).sum(0).tolist())
(folder/'summary.json').write_text(json.dumps(agg,allow_nan=False))
