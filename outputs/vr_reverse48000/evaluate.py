import json,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from pathlib import Path
root=Path(__file__).resolve().parent
import sys
import io,zipfile
base=Path(sys.argv[1])
output=base/'outputs/vr_reverse48000'
pack=zipfile.ZipFile(base/'checkpoints/vr_t8_cross48000/pack.zip')
D=dict(np.load(io.BytesIO(pack.read('base.npz'))))
arms=['ACC','both','R2','R3','R4','R5','R6']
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
        keep=gate&tr[None,:]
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
    scores={};accept={}
    for k,v in oof.items():
        loc=np.array([cut(z[train],b[train]) for z,b in zip(v,y)])
        limit=np.array([np.nextafter(np.sort(z[train&b])[int(.05*(train&b).sum())],-np.inf) for z,b in zip(v,y)])
        tau=np.maximum(-9.99,np.minimum(loc,limit)) if k!='B0' else np.zeros(10)
        scores[k]=pred[k]-tau[:,None]
        accept[k]=scores[k]>0
        assert np.array_equal(accept[k][~g],ref[~g])
    return scores,accept,g

def run(hold):
    names=['B0']+arms
    val={k:np.zeros_like(y,dtype=float) for k in names}
    dec={k:np.zeros_like(y) for k in names}
    seen=np.zeros(len(w),int)
    for i in range(5 if hold else 1):
        train=cal&(w%5!=i) if hold else cal
        test=q&(w%5==i) if hold else q
        if hold:assert not set(w[train])&set(w[test])
        scores,accept,g=block(train,test,w//5%5 if hold else w%5)
        seen[test]+=1
        for k in names:
            val[k][:,test]=scores[k];dec[k][:,test]=accept[k]
    assert np.array_equal(seen,q.astype(int))
    results={}
    for k in names:
        z=val[k];a=dec[k];ref=dec['ACC']
        def counts(m):
            f=((~y)&a&m).sum();t=(y&~a&m).sum()
            return [int(f),int(t)]
        def diagnostic(b,s):
            f,t,_=roc_curve(b,s,drop_intermediate=False)
            return np.array([np.interp(0,f+t-1,f),f[t>=.95].min(),1-t[f<=.03].max()])*100
        per={};roc=[]
        for idx in range(10):
            mask=q[None,:]&(np.arange(10)==idx)[:,None]
            diag=diagnostic(y[idx,q],z[idx,q])
            roc.append(diag)
            per[f'U{idx+1:02d}']=counts(mask)+diag.round(6).tolist()
        fix=[int((v&q).sum()) for v in (ref&~a&~y,~ref&a&~y,~ref&a&y,ref&~a&y)]
        fa,fr=counts(q)
        rates=[fa/108,fr/12,(fa+9*fr)/216]+np.mean(roc,0).tolist()
        results[k]=dict(counts=[fa,fr],rates=np.round(rates,6).tolist(),switches=fix,users=per,
            repeat=[counts(r==t) for t in (5,6,7)],fold=[counts(q&(w%5==i)) for i in range(5)])
        assert fa==counts(q)[0] and fa==int((ref&~y&q).sum())-fix[0]+fix[1] and fr==int((~ref&y&q).sum())-fix[2]+fix[3]
    print('held' if hold else 'same',[(k,v['counts']) for k,v in results.items()],flush=True)
    return results
assert cal.sum()==800 and q.sum()==1200

results={}
data=np.stack([np.load(base/'work/vr_t8_cross48000'/f'row{i}.npy') for i in range(1,11)],axis=1)
assert data.shape==(4,10,3199,7) and np.isfinite(data).all()
original=D['ACC']

for k,step in enumerate((0,10,20,30)):
    nw=(w+step)%40
    assert np.all((nw==w)==(step==0)) and np.all(nw%5==w%5)
    D['ACC']=data[k,:,:,:5]
    D['audio']=data[k,:,:,5:6]
    D['cycle']=data[k,:,:,6:]
    D['both']=data[k,:,:,5:]
    extras=np.stack([np.load(root/f'local{i}.npy')[:,k] for i in range(1,11)])
    def fill(a):
        x=np.zeros((10,len(w),1))
        x[:,r>=3,0]=a
        return x
    D['R2']=fill(extras[:,0])
    D['R4']=fill(extras[:,1])
    scores=np.stack([np.load(root/f'full{i}.npy') for i in range(1,11)])
    def margin(roll):
        return fill(np.stack([np.delete(row,(i+roll)%10,0).min(0)-row[(i+roll)%10] for i,row in enumerate(scores)]))
    D['R3']=margin(0)
    D['R5']=np.concatenate([D['both'],D['R3']],axis=2)
    D['R6']=np.concatenate([D['both'],margin(1)],axis=2)
    results[str(step)]=run(True)
    assert results[str(step)]['both']['counts']==json.loads((base/'outputs/vr_t8_cross48000/metrics.json').read_text())[str(step)]['both']['counts']
(output/'metrics.json').write_text(json.dumps(results))
