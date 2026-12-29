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
import tas51 as tas50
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
src=src[:src.index('oof={}')]
src=src.replace("a=normalize(D['ACC'],tr)[:,:,:3]@","a=views('ACC',tr)[:,:,:3]@")
exec(src)
def views(key,tr):
    h=normalize(D[key],tr)
    if key=='ACC':
        h[:,:,0]=(1-alpha)*h[:,:,0]+alpha*normalize(ts,tr)[:,:,0]
    return h
result={}
weights={'ACC':[],'Errors':[]}
for omit in ids:
    bg=(omit+np.arange(2))%10+1
    people=np.setdiff1d(list(ids),np.r_[omit,bg])
    assert len(people)==7
    cal=(r>=3)&(r<5)
    tr0=cal&np.isin(u,people)
    assert not np.isin(u[tr0],np.r_[omit,bg]).any()
    y=u[None,:]==people[:,None]
    cells=[[np.flatnonzero((u==i)&(w==word)&(r<3)) for i in people] for word in range(40)]
    assert min(len(j) for row in cells for j in row)>=2
    E,Q,P=[np.array([[z0[fn(j)].mean(0) for j in row] for row in cells]) for fn in [lambda j:j[:1],lambda j:j[1:],lambda j:j]]
    scores=tas50.evaluate(unit(P.reshape(-1,192)).reshape(P.shape)[w],z0,tas50.trainbank(E,Q))
    assert np.allclose(scores[0],allsc[0][:,people-1],atol=.00001)
    ts=scores[2].T[:,:,None].astype(float)
    a=cache['ACC'][people-1].copy()
    for j,i in enumerate(people):
        a[j,:,0]=allsc[0][:,i-1]
        for k in (1,2):a[j,:,k]=allsc[2*i-2+k][:,i-1]
    D={'ACC':a,'Errors':cache['T8'][people-1,:,2:4]}
    grid=[0,.25,.5,.75,1]
    stats={k:[] for k in weights}
    output={k:[] for k in weights}
    for alpha in grid:
        oof={key:np.zeros(y.shape) for key in weights}
        for k in range(5):
            te=cal&(w%5==k)&(u!=omit)
            for key,v in fit(tr0&(w%5!=k),te).items():
                if key in weights:oof[key][:,te]=v
        pred=fit(tr0,q)
        for key,v in oof.items():
            def lock(rep):
                loc=[]
                for z,b in zip(v,y):
                    sel=(r==rep)&(b|np.isin(u,bg))
                    assert (b&sel).sum()==40 and (~b&sel).sum()==80
                    rule=cut(z[sel],b[sel])
                    cap=np.nextafter(np.sort(z[b&sel])[2],-np.inf)
                    loc.append(max(-9.99,min(9.99,rule,cap)))
                return np.array(loc)
            d=v-lock(3)[:,None]
            stats[key].append([(d[:,(r==3)&np.isin(u,bg)]>0).mean(),(d[y&(r==3)]<=0).mean()])
            output[key].append(pred[key]-lock(4)[:,None])
    for key in weights:
        risk=np.array(stats[key])
        sel=min([1,2,3],key=lambda i:(max(risk[i]-risk[0]),risk[i].mean(),i))
        weights[key].append(grid[sel])
        for tag,p in zip(['raw','q25','q50','q75','tas','dev'],output[key]+[output[key][sel]]):
            for j,i in enumerate(people):
                b=y[j,q]
                keep=b|(u[q]==omit)
                result.setdefault((key,tag,int(i)),[]).append((p[j,keep],b[keep]))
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
summary['weights']=weights
Path('same51.json').write_text(json.dumps(summary,separators=(',',':')))
