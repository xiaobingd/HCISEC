import json,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from pathlib import Path
root=Path(__file__).resolve().parent
D=dict(np.load(root/'private.npz'))
D['Shift']=np.roll(D['T8'],1,axis=0)
for k,idx in dict(G=[0],C=[1],GE=[2],CE=[3],Stats=[0,1],Errors=[2,3]).items():
    D[k]=D['T8'][:,:,idx]
extra_keys=[]
for k in ('T6','T7','AE','AE43','AE44','NoGAN42','NoGAN43','NoGAN44'):
    D[k+'err']=D[k][:,:,2:]
    extra_keys.append(k+'err')
for j in range(1,10):
    D['swap'+str(j)]=np.roll(D['Errors'],j,axis=0)
    extra_keys.append('swap'+str(j))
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
    x={k:views(k,tr) for k in D}
    # One SD of calibration impostor scores, same gate for all comparisons.
    gate=np.abs(m)<=1.
    assert (gate[:,tr]&y[:,tr]).sum()>10
    out={'B0':m[:,te]}
    groups={'ACC':[],'Errors':['Errors']}
    for k in extra_keys:groups[k]=[k]
    for key,extra in groups.items():
        v=np.concatenate([x['ACC']]+[x[k] for k in extra],axis=2)
        keep=gate&tr[None,:]
        a=v[keep];b=y[keep]
        avg=a.mean(0);sd=a.std(0).clip(.01)
        model=LogisticRegression(C=.02,max_iter=300).fit((a-avg)/sd,b,sample_weight=np.where(b,9.,1.))
        z=model.decision_function(((v[:,te]-avg)/sd).reshape(-1,v.shape[-1])).reshape(10,-1)
        out[key]=np.where(gate[:,te],z.clip(-10,10),11*np.sign(m[:,te])+m[:,te])
    return out
oof={}
for k in range(5):
    tr=cal&(w%5!=k);te=cal&(w%5==k)
    for name,v in fit(tr,te).items():
        oof.setdefault(name,np.zeros_like(y,dtype=float))[:,te]=v
th={k:(0 if k=='B0' else float(cut(v[:,cal],y[:,cal]))) for k,v in oof.items()}
assert all(abs(t)<10 for t in th.values())
# Equal-cost logistic operating point, global and individual cross-fitted cutoffs.
rules={}
for k,v in oof.items():
    loc=np.array([cut(z[cal],b[cal]) for z,b in zip(v,y)])
    assert np.all(np.abs(loc)<10)
    limit=np.array([np.nextafter(np.sort(z[cal&b])[4],-np.inf) for z,b in zip(v,y)])
    rules[k]=dict(local=loc,capped=np.maximum(-9.99,np.minimum(loc,limit)))
rules['B0']={'locked':np.zeros(10)}
pred=fit(cal,q)
truth=y[:,q];ref=pred['B0']>0
gate=np.abs(pred['B0'])<=1.
out={}
for key,z in pred.items():
  for rule,tau in rules[key].items():
    accept=z>tau[:,None]
    assert np.array_equal(accept[~gate],ref[~gate])
    rows={}
    for i,(a,b,old) in enumerate(zip(accept,truth,ref)):
        f,t,_=roc_curve(b,z[i],drop_intermediate=False)
        fields=[a&~b,~a&b,old&~a&~b,~old&a&~b,~old&a&b,old&~a&b,gate[i]]
        rows[f'U{i+1:02d}']=[int(v.sum()) for v in fields]+[float(np.interp(0,f+t-1,f)),float(f[t>=.95].min()),float(1-t[f<=.03].max())]
    total=np.sum(list(rows.values()),axis=0)
    fa=total[0]/108;fr=total[1]/12
    name=key+'_'+rule
    out[name]=dict(rows=rows,calFR=[int((oof[key][i,cal&b]<=tau[i]).sum()) for i,b in enumerate(y)],metrics=[fa,fr,(fa+fr)/2,*list(total[7:]*10)],changes=total[:7].astype(int).tolist())
    print(name,np.round(out[name]['metrics'],3),flush=True)
assert out['B0_locked']['changes'][:2]==[426,56]
(root/'controls.json').write_text(json.dumps(out))