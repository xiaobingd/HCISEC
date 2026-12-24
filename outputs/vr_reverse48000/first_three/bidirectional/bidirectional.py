import json,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from pathlib import Path
root=Path(__file__).resolve().parent
import sys
import io,zipfile
root=root/'reverse_eval'
output=root
D=dict(np.load(root.parent.parent/'vr_complement_gate/private.npz'))
arms=['ACC','both','R4','audio','cycle']
w,r,u=[D.pop(k) for k in ['w','r','u']]
y=u[None,:]==np.arange(1,11)[:,None]
cal=(r>=3)&(r<5)
q=r>=5
def cut(z,b):
    pos=np.sort(z[b]);neg=np.sort(z[~b])
    t=np.unique(np.r_[-np.inf,pos,neg])
    fa=1-np.searchsorted(neg,t,side='right')/len(neg)
    fr=np.searchsorted(pos,t,side='right')/len(pos)
    fa=fa.round(12);fr=fr.round(12)
    return t[np.lexsort((fa,fa+fr,np.maximum(fa,fr)))[0]]
def normalize(x,tr):
    return np.stack([(a-a[tr&~b].mean(0))/a[tr&~b].std(0).clip(1e-7) for a,b in zip(x,y)])
def views(key,tr):
    a=normalize(D[key],tr)
    if key not in ('ACC','both','audio','cycle'):return a
    # Among all other claims, use the strongest competitor on this recording.
    c=np.stack([np.delete(a,i,0).max(0) for i in range(10)])
    return np.concatenate([a,a-c],axis=2)
def baseline(tr):
    a=normalize(D['ACC'],tr)[:,:,:3]@np.array([.75,.125,.125])
    return np.stack([(v-cut(v[tr],b[tr]))/v[tr&~b].std() for v,b in zip(a,y)])
def fit(tr,te):
    m=baseline(tr)
    x={k:views(k,tr) for k in arms}
    # One SD of calibration impostor scores, same gate for all comparisons.
    gate=np.abs(m)<=1.
    assert (gate[:,tr]&y[:,tr]).sum()>10
    out={'B0':m[:,te]}
    groups={k:([k] if k!='ACC' else []) for k in arms}
    for key,extra in groups.items():
        v=np.concatenate([x['ACC']]+[x[k] for k in extra],axis=2)
        keep=gate&tr[None,:]&(np.arange(10)[:,None]<3)
        a=v[keep];b=y[keep]
        avg=a.mean(0);sd=a.std(0).clip(.01)
        model=LogisticRegression(C=.02,max_iter=300).fit((a-avg)/sd,b,sample_weight=np.where(b,9.,1.))
        z=model.decision_function(((v[:,te]-avg)/sd).reshape(-1,v.shape[-1])).reshape(10,-1)
        out[key]=np.where(gate[:,te],z.clip(-10,10),11*np.sign(m[:,te])+m[:,te])
    return out

def block(train,test,folds):
    assert not (train&test).any() and (cal|~train).all() and (q|~test).all()
    oof={}
    for fold in np.unique(folds[train]):
        tr=train&(folds!=fold);te=train&(folds==fold)
        assert not set(w[tr])&set(w[te])
        for k,v in fit(tr,te).items():
            oof.setdefault(k,np.zeros_like(y,dtype=float))[:,te]=v
    pred=fit(train,test)
    ref=pred['B0']>0
    g=np.abs(pred['B0'])<=1.
    scores={};accept={};cuts={}
    for k,v in oof.items():
        loc=np.array([cut(z[train],b[train]) for z,b in zip(v,y)])
        limit=np.array([np.nextafter(np.sort(z[train&b])[int(.05*(train&b).sum())],-np.inf) for z,b in zip(v,y)])
        tau=np.maximum(-9.99,np.minimum(loc,limit)) if k!='B0' else np.zeros(10)
        cuts[k]=tau
        scores[k]=pred[k]-tau[:,None]
        accept[k]=scores[k]>0
        assert np.array_equal(accept[k][~g],ref[~g])

    passed=accept['both'][:3]
    out={'original':passed}
    allowed=train&(np.abs(oof['B0'][:3])<=1)
    prior=oof['both'][:3]>cuts['both'][:3,None]
    rules={'acc':('ACC','ACC'),'audio':('audio',None),'r4':(None,'R4'),
           'joint':('audio','R4'),'cycle':('cycle','R4'),'acc_r4':('ACC','R4'),'audio_acc':('audio','ACC')}
    for name,(rescue,veto) in rules.items():
        d=passed.copy()
        for i in range(3):
            neg=allowed[i]&~prior[i]&~y[i]
            pos=allowed[i]&prior[i]&y[i]
            if rescue and neg.any():
                upper=oof[rescue][i,neg].max()
                d[i,g[i]&~passed[i]&(pred[rescue][i]>upper)]=True
            if veto and pos.any():
                lower=oof[veto][i,pos].min()
                d[i,g[i]&passed[i]&(pred[veto][i]<lower)]=False
        assert np.array_equal(d[~g[:3]],passed[~g[:3]])
        out[name]=d
    return out
data=np.stack([np.load(root/f'row{i}.npy') for i in range(1,11)],axis=1)
previous=json.loads((root/'three.json').read_text())
results={}
for k,step in enumerate([0,10,20,30]):
    D['ACC']=data[k,:,:,:5]
    D['both']=data[k,:,:,5:]
    D['audio']=data[k,:,:,5:6]
    D['cycle']=data[k,:,:,6:]
    D['R4']=np.zeros((10,len(w),1))
    D['R4'][:3,r>=3,0]=np.stack([np.load(root/f'local{i}.npy')[1,k] for i in range(1,4)])
    decisions={}
    for fold in range(5):
        tr=cal&(w%5!=fold);te=q&(w%5==fold)
        for name,z in block(tr,te,w//5%5).items():
            decisions.setdefault(name,np.zeros_like(y[:3]))[:,te]=z
    res={}
    for name,a in decisions.items():
        fa=(a&~y[:3]&q).sum(1);fr=(~a&y[:3]&q).sum(1)
        old=decisions['original']
        events=[int((q&m).sum()) for m in (old&~a&~y[:3],~old&a&~y[:3],~old&a&y[:3],old&~a&y[:3])]
        res[name]=dict(events=events,counts=[int(fa.sum()),int(fr.sum())],users=np.stack([fa,fr],1).tolist())
    assert previous[str(step)]['both']['counts']==res['original']['counts']
    results[str(step)]=res
    print(step,[v['counts'] for v in res.values()],flush=True)
(output/'bidirectional.json').write_text(json.dumps(results))
