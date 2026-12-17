"""Frozen feature audit. All inputs private, output aggregates only."""
from pathlib import Path
import numpy as np
import json, time
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

D=Path('D:/Codex/HCISEC')
P=D/'work/vr_feature_probe'
O=D/'outputs/vr_feature_probe'
data=np.load(D/'work/vr_temporal600_auth_ten/acc_eval_private.npz')
u,w,r,x=[data[k] for k in ('u','w','r','acc192')]
assert len(set(zip(u,w,r)))==len(u)==3199 and set(r)==set(range(8))
fit=r<3
cal=(r>=3)&(r<5)
q=r>=5
assert q.sum()==1200
first=np.array([[np.flatnonzero(fit&(u==i)&(w==j))[np.argmin(r[fit&(u==i)&(w==j)])] for j in range(40)] for i in range(1,11)])
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def white(z):
    cells=z[first]
    a=(cells-cells.mean(1,keepdims=True)).reshape(400,-1)
    _,s,v=np.linalg.svd(a,full_matrices=False)
    corr=(1/np.sqrt(1+s*s/(np.sum(s*s)/z.shape[1]))-1)[:,None]*v
    return unit(z+(z@v.T)@corr)
def margin(z,train):
    p=np.array([unit(np.stack([z[train&(w==j)&(u==i)].mean(0) for i in range(1,11)])) for j in range(40)])
    scores=np.einsum('nd,nkd->nk',z,p[w])
    return scores[:,owner-1]-np.delete(scores,owner-1,axis=1).max(1)
def lr(z):
    m=LogisticRegression(C=1,class_weight='balanced',max_iter=500)
    return m.fit(z[fit],who[fit]).decision_function(z)
def scale(z):
    a=z[cal&~who]
    return (z-a.mean())/max(a.std(),1e-8)
def metrics(s,ref):
    assert np.isfinite(s).all()
    cut=np.nextafter(np.quantile(s[cal&~who],.95,method='higher'),np.inf)
    fa=(s>=cut)&q&~who
    fr=(s<cut)&q&who
    far=fa.sum()/(q&~who).sum()
    frr=fr.sum()/(q&who).sum()
    f,t,_=roc_curve(who[q],s[q],drop_intermediate=False)
    ef,et,_=roc_curve(who[q],s[q])
    j=np.argmin(abs(ef+et-1))
    hard=q&~who&(ref>np.quantile(ref[cal&~who],.95,method='higher'))
    return dict(eer=float((ef[j]+1-et[j])/2),auc=float(roc_auc_score(who[q],s[q])),
        far=float(far),frr=float(frr),hter=float((far+frr)/2),far5=float(f[t>=.95-1e-10].min()),
        hard_auc=float(roc_auc_score(who[hard|(q&who)],s[hard|(q&who)])),
        fa=int(fa.sum()),fr=int(fr.sum()),fixed_fa=int((hard&~fa).sum()),new_fa=int((~hard&fa).sum()))

def probe(z):
    b={k:margin(v,fit) for k,v in z.items()}
    out=dict(b)
    for k,v in z.items():
        out[k+'_LR']=lr(v)
    out['concat_LR']=lr(np.concatenate(list(z.values()),1))
    for k in ['GA','CA','GA_CA']:
        keys={'GA_CA':['GA','CA']}.get(k,[k])
        out['ACC+'+k]=.75*scale(b['ACC'])+.25*np.mean([scale(out[j]) for j in keys],0)
    return out

def evaluate(owner):
    global cal
    d=np.load(P/f'private{owner}.npz')
    ix=d['match']
    assert np.all(fit[ix]&who[ix]) and len(np.unique(ix))==len(ix) and len(set(w[ix]))==40
    z={'ACC':wx}
    for k in ['ga','ca']:
        v=d[k]
        sc=StandardScaler().fit(v[fit&who])
        z[k.upper()]=white(unit(sc.transform(v)))
    out=probe(z)
    out['raw_stats']=margin(white(unit(StandardScaler().fit(raw[fit&who]).transform(raw))),fit)
    out['ACC+raw_stats']=.75*scale(out['ACC'])+.25*scale(out['raw_stats'])
    for k,v in z.items():
        registration=np.zeros(len(u))
        for rep in range(3):
            registration[r==rep]=margin(v,fit&(r!=rep))[r==rep]
        shift[k]=dict(register=float(roc_auc_score(who[fit],registration[fit])),
            calibration=float(roc_auc_score(who[cal],out[k][cal])),
            query=float(roc_auc_score(who[q],out[k][q])))
    # Compare enrollment references on the same indices with one shared transform.
    sc=StandardScaler().fit(d['ga'][ix])
    y=unit(sc.transform(d['ga']))
    for key,a in [('GENref',d['ga'][ix]),('REALref',d['a']),('CY',d['cy'])]:
        ref=unit(sc.transform(a))
        p=unit(np.stack([ref[w[ix]==j].mean(0) for j in range(40)]))
        out[key]=(y*p[w]).sum(1)
        out['ACC+'+key]=.75*scale(out['ACC'])+.25*scale(out[key])
    out['ACC+all']=.75*scale(out['ACC'])+.25*np.mean([scale(out[k]) for k in ('GA','CA','CY')],0)
    # Fit a common fusion rule on registration repetitions only.
    train=np.zeros((len(u),3))
    for rep in range(3):
        keep=fit&(r!=rep)
        for j,v in enumerate(z.values()):
            train[r==rep,j]=margin(v,keep)[r==rep]
    test=np.stack([out[k] for k in z],1)
    for n in (2,3):
        sc=StandardScaler().fit(train[fit,:n])
        m=LogisticRegression(C=1,class_weight='balanced').fit(sc.transform(train[fit,:n]),who[fit])
        out[f'stack{n}']=m.decision_function(sc.transform(test[:,:n]))
    # Secondary probe: one new repetition for fitting, another for calibration.
    original=cal
    cal=r==4
    extra={}
    fitted={}
    for keys in [('ACC',),('ACC','GA'),('ACC','GA','CA'),('ACC','GA','CA','CY'),('ACC','raw_stats')]:
        test=np.stack([out[k] for k in keys],1)
        sc=StandardScaler().fit(test[r==3])
        m=LogisticRegression(C=1,class_weight='balanced').fit(sc.transform(test[r==3]),who[r==3])
        name='/'.join(keys)
        fitted[name]=m.coef_[0].tolist()
        extra[name]=metrics(m.decision_function(sc.transform(test)),out['ACC'])
    extra['fixed']=metrics(.75*scale(out['ACC'])+.25*scale(out['GA']),out['ACC'])
    cal=original
    return dict(extra=extra,weights=fitted,shift=shift,paired=int(len(ix)),methods={k:metrics(s,out['ACC']) for k,s in out.items()})

results={}
import torch
torch.set_num_threads(2)
t=torch.from_numpy(data['spectrogram'])
raw=torch.cat([t.mean(-1),t.std(-1),*(v.mean(-1) for v in t.chunk(4,-1))],1).flatten(1).numpy()
with threadpool_limits(2):
    wx=white(x)
    for owner in range(1,7):
        shift={}
        who=u==owner
        for _ in range(900):
            path=P/f'private{owner}.npz'
            if path.exists():
                time.sleep(1)
                break
            time.sleep(3)
        results[f'U{owner:02}']=evaluate(owner)
        macro={k:{j:float(np.mean([v['methods'][k][j] for v in results.values()])) for j in row} for k,row in results['U01']['methods'].items()}
        (O/'audit_final.json').write_text(json.dumps(dict(users=results,macro=macro,secondary={k:{j:float(np.mean([v['extra'][k][j] for v in results.values()])) for j in row} for k,row in results['U01']['extra'].items()}),indent=2))
        print(owner,{k:round(v['far5']*100,2) for k,v in macro.items()},flush=True)
