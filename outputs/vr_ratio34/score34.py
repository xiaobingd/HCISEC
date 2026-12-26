from core import *
out=Path('ratio34')
out.mkdir(exist_ok=True)
keys=['FAR','FRR','HTER','EER','AUC']
def measure(s):
    result=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        result.append([[m[k] for k in keys] for i in range(10) for m in [independent_metrics(U[b]==i+1,s[np.searchsorted(ev,b),i],tau)]])
    return np.array([result[0],np.mean(result[1:],0)])
for arm in ['A0','A2','A1','acc','paired','window','person']:
    rows=[]
    for seed in (42,43,44):
        if arm.startswith('A'):
            rows.append(np.load(f'study28/{arm}_{seed}.npy')[-1])
            continue
        s=np.mean([np.load(out/f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
        s=s-np.stack([np.delete(s,i,1).max(1) for i in range(10)],1)
        rows.append(measure(s))
    for j,a in enumerate(np.array(rows).transpose(1,0,2,3)):
        for i,v in enumerate(np.vstack([a.mean((0,1)),a.mean(1),a.mean(0)])):
            print('R',arm,j,i,*np.round(v*100,4))
