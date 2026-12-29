import numpy as np,torch,json
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
torch.set_num_threads(1)
root=Path.cwd()
pool=root.parent/'vr_ae_ablate'
D=Path('/root/vr_fullband_resume_42522')
prep=Path('prepare.py').read_text()
import tas50
cache=dict(np.load('private.npz'))
u,w,r=[cache[k] for k in ('u','w','r')]
ids=range(1,11)
exec(prep[prep.index("with np.load(D/'acc_eval_private"):prep.index('    p=np.array([unit')] .replace('len(x)==3199','len(u)==3199')+'    return z\n')
z0=score(raw)
allsc=np.load('direct49_private.npy')
src=Path('ablate.py').read_text()
src=src[src.index('def cut'):src.index('truth=y[:,q]')]
src=src[:src.index('    groups=')]+"    groups={'ACC':[],'Errors':['Errors']}\n"+src[src.index('    for key,extra'):]
src=src.replace('reshape(10,-1)','reshape(len(y),-1)').replace('range(10)','range(len(y))')
src=src[:src.index('def views')]+"""def views(key,tr):
    return normalize(D[key],tr)
"""+src[src.index('def baseline'):]
result={}
for omit in ids:
    cal=(r>=3)&(r<5)&(u!=omit)
    people=np.array([i for i in ids if i!=omit])
    y=u[None,:]==people[:,None]
    cells=[[np.flatnonzero((u==i)&(w==word)&(r<3)) for i in people] for word in range(40)]
    assert min(len(j) for row in cells for j in row)>=2
    E,Q,P=[np.array([[z0[fn(j)].mean(0) for j in row] for row in cells]) for fn in [lambda j:j[:1],lambda j:j[1:],lambda j:j]]
    scores=tas50.evaluate(unit(P.reshape(-1,192)).reshape(P.shape)[w],z0,tas50.trainbank(E,Q))
    assert np.allclose(scores[0],allsc[0][:,people-1],atol=.00001)
    for tag,v in zip(['raw','as','tas'],scores):
        a=cache['ACC'][people-1].copy()
        for j,i in enumerate(people):
            a[j,:,0]=allsc[0][:,i-1] if tag=='raw' else v[:,j]
            for k in (1,2):a[j,:,k]=allsc[2*i-2+k][:,i-1]
        D={'ACC':a,'Errors':cache['T8'][people-1,:,2:4]}
        exec(src)
        for key in ('ACC','Errors'):
            for j,i in enumerate(people):
                z=pred[key][j]-rules[key]['capped'][j]
                b=y[j,q]
                keep=b|(u[q]==omit)
                result.setdefault((key,tag,int(i)),[]).append((z[keep],b[keep]))
    print(omit,flush=True)
summary={}
for (k,m,i),rows in result.items():
    z,b=map(np.concatenate,zip(*rows))
    fa=(z[~b]>0).mean()
    fr=(z[b]<=0).mean()
    f,t,_=roc_curve(b,z,drop_intermediate=False)
    summary.setdefault(k+'_'+m,[]).append(np.array([fa,fr,(fa+fr)/2,np.interp(0,f+t-1,f)])*100)
for k,v in summary.items():
    print(k,np.mean(v,0),flush=True)
    summary[k]=np.round(v,5).tolist()
for name in ('ACC','Errors'):
    assert np.allclose(summary[name+'_raw'],json.loads(Path('direct49.json').read_text())[name+'_drop'])
Path('same50.json').write_text(json.dumps(summary,separators=(',',':')))
