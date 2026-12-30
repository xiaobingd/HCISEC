"""Rescore all folds with separate thresholds for each arm and seed."""
from core import *
from pathlib import Path
import json
import numpy as np
folder=Path('grad59')
keys=['FAR','FRR','HTER','EER','AUC']
def evaluate(s,ac,b):
    c=s[np.searchsorted(ev,ac)]
    tau=np.nextafter(np.quantile(c[U[ac,None]!=USERS],.95,method='higher'),np.inf)
    y=U[b,None]==USERS
    z=s[np.searchsorted(ev,b)]
    m=[independent_metrics(y[:,j],z[:,j],tau) for j in range(10)]
    return np.array([[v[k]*100 for k in keys] for v in m]),z>=tau
rows={};flags={}
for arm in ['A1','A2','Joint','ID39','Protect']:
    for seed in (42,43,44):
        s=np.mean([np.load((Path('.') if arm.startswith('A') else folder if arm=='Protect' else Path('joint58'))/f'{arm}_{seed}_{f}.npy') for f in range(3)],axis=0)
        assert s.shape==(len(ev),10) and np.isfinite(s).all()
        c=np.stack([np.delete(s,j,1).max(1) for j in range(10)],1)
        for name,v in [('competition',s-c),('no_competition',s)]:
            res=[evaluate(v,a,b) for _,a,b in trials]
            k=arm+'_'+name
            rows.setdefault(k,[]).append([res[0][0],np.mean([v[0] for v in res[1:]],0)])
            flags.setdefault(k,[]).append(res[0][1])
agg=dict(metrics_pct=keys,sets=['historical','development'],arms={},comparisons={})
for k,value in rows.items():
    z=np.array(value)
    assert z.shape==(3,2,10,5)
    rows[k]=z
    agg['arms'][k]=dict(mean=z.mean((0,2)).tolist(),seed=z.mean(2).tolist(),user=z.mean(0).tolist())
    print(k,z.mean((0,2)).round(4))
ix=np.random.default_rng(5656).integers(0,10,(10000,10))
for match in ['competition','no_competition']:
    k='Protect_'+match
    for alt in ['A1','A2','ID39','Joint']:
        b=alt+'_'+match
        delta=rows[k]-rows[b]
        cases=delta.mean(0)
        ci=np.quantile(cases[:,ix,:].mean(2),[.025,.975],axis=1)
        a2,other=np.array(flags[k]),np.array(flags[b])
        yes=U[q,None]==USERS
        switches=np.stack([(a2&~other&yes).sum(1),(~a2&other&yes).sum(1),(~a2&other&~yes).sum(1),(a2&~other&~yes).sum(1)],axis=2)
        agg['comparisons'][k+'-vs-'+b]=dict(mean=cases.mean(1).tolist(),lo=ci[0].tolist(),hi=ci[1].tolist(),
          omit_target=((cases.sum(1,keepdims=True)-cases)/9).tolist(),improved_users=(cases<0).sum(1).tolist(),
          both_better_users=(cases[:,:,:2]<0).all(2).sum(1).tolist(),both_better_seeds=(delta.mean(2)[:,:,:2]<0).all(2).sum(0).tolist(),
          historical_switches_per_seed=switches.sum(1).tolist(),historical_switches_per_user=switches.mean(0).tolist())
from scipy.stats import spearmanr
from itertools import permutations
y=np.load('labels57.npz')['Y'][:,:,1:]
diag=[]
for seed in (42,43,44):
    for fold in range(3):
        state=load(folder/f'Protect_{seed}_{fold}.pt')
        net=ResidualPredictor(64,True)
        net.load_state_dict(state['model'])
        aux=nn.Conv1d(64,2,1)
        aux.load_state_dict(state['aux'])
        chunks=[]
        def read(module,inps,tensor):
            chunks.append(aux(tensor).mean(2).detach().numpy())
        net.merge.register_forward_hook(read)
        held=np.isin(w,folds[fold])
        n=np.load(f'normalization_fold{fold}_private.npz')
        encode(net.eval(),idx[held],n['mean'][None,:,None],n['std'][None,:,None])
        pred=np.vstack(chunks)
        def cells(x):
            return np.array([[np.nanmean(x[(u[held]==i)&(w[held]==l)].reshape(-1,2),0) for i in USERS] for l in folds[fold]])
        p,t=cells(pred),cells(y[held])
        diag.append([[float(np.mean([spearmanr(a[i,:,k],b[j,:,k]).statistic for i,j in permutations(range(4),2)])) for a,b in [(p,t),(p,p),(t,t)]] for k in range(2)])
agg['diagnostics']=diag
agg['stats']=[json.loads((folder/f'Protect_{seed}_{fold}.json').read_text()) for seed in (42,43,44) for fold in range(3)]
print('conflicts',sum(s['negative'] for s in agg['stats']),sum(s['after_negative'] for s in agg['stats']))
print('diag',np.mean(diag,0))
(folder/'summary.json').write_text(json.dumps(agg,allow_nan=False))
