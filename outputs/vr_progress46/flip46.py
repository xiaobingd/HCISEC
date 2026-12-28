from core import *
def decisions(arm,seed):
    s=np.mean([np.load(f'progress46/{arm}_{seed}_{f}.npy') for f in range(3)],0)
    s-=np.stack([np.delete(s,i,1).max(1) for i in range(10)],1)
    out=[]
    for _,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        out.append(np.stack([U[b,None]==USERS,s[np.searchsorted(ev,b)]>=tau]))
    return [out[0],np.concatenate(out[1:],axis=1)]
r={}
for seed in (42,43,44):
    z=decisions('progress',seed)
    for arm in ('shuffle','A2','fixed'):
        for stage,(y,p),(v,b) in zip(('history','dev'),z,decisions(arm,seed)):
            assert np.array_equal(y,v)
            r[f'{seed}_{stage}_{arm}']=[int((t&(p==y)&(b!=y)).sum()) for t in (y,~y)]+[int((t&(p!=y)&(b==y)).sum()) for t in (y,~y)]
Path('flip46.json').write_text(json.dumps(r))
