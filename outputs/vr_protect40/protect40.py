from core import *
out=Path('protect40')
out.mkdir(exist_ok=True)
keys=['FAR','FRR','HTER','EER','AUC']
def measure(s):
    result=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        result.append([[m[k] for k in keys] for i in range(10) for m in [independent_metrics(U[b]==i+1,s[np.searchsorted(ev,b),i],tau)]])
    return np.array([result[0],np.mean(result[1:],0)])
from collections import defaultdict
scores=defaultdict(list)
audit=defaultdict(list)
for f in range(3):
    d=np.load(f't_42_{f}.npz')
    held=np.isin(w,folds[f])
    mask=d['mask'].astype(bool)
    assert np.array_equal(idx,d['indices']) and not held[mask].any()
    X=ref['embeddings'][f].astype(float)
    B=np.load(f'ref{f}.npy').astype(float)
    assert np.isfinite(X).all() and np.isfinite(B).all()
    def cells(data):
        t=np.array([[data[mask&(u==i)&(w==j)].mean(0) for j in np.unique(w[~held])] for i in USERS])
        assert np.isfinite(t).all() and t.shape[:2]==(10,8)
        return t
    t=cells(X)
    x=t-t.mean(1,keepdims=True)
    mu=t.mean(1)
    C=mu-mu.mean(0)
    S=C.T@C
    H=np.array([[X[(u==i)&(w==j)].mean(0) for j in folds[f]] for i in USERS])
    between=H.mean(1)-H.mean((0,1))
    within=H-H.mean(1,keepdims=True)
    y=cells(d['target'].astype(float))
    y-=y.mean(1,keepdims=True)
    y/=y.std((0,1)).clip(.001)
    def score(key,P=None,strength=1):
        if P is not None and strength==1 and not key.startswith(('speaker','shuffle')):
            audit[key].append([100*np.sum((a@P)**2)/np.sum(a*a) for a in (C,between,within)])
        def apply(t):
            return t if P is None else unit(t-strength*(t@P)@P.T)
        _,z,_,anchor=space(apply(X[held]),apply(B),u[held],w[held])
        ii=np.searchsorted(ev,reg)
        scores[key].append(np.column_stack([dual_column(z,ii[i],anchor[i]) for i in range(10)]))
    score('base')
    from scipy.linalg import eigh
    def protect(M,ratio=1):
        Breg=S+np.eye(len(S))*ratio*np.trace(S)/len(S)
        _,v=eigh(M@M.T,Breg,subset_by_index=[len(S)-2,len(S)-1])
        Q=np.linalg.qr(v)[0]
        assert np.allclose(Q.T@Q,np.eye(2))
        return Q
    def cross(t):return x.reshape(80,-1).T@t.reshape(80,-1)
    for name,M in [('acc',x.reshape(80,-1).T),('word',x.mean(0).T),('audio',cross(y))]:
        score(name+'_2',np.linalg.svd(M,full_matrices=False)[0][:,:2])
        Q=protect(M)
        score(name+'_guard',Q)
        score(name+'_halfguard',Q,.5)
        if name=='audio':
            for k in (.1,10):score('ridge'+str(k),protect(M,k))
    rng=np.random.default_rng(390+f)
    def derange(n):
        while True:
            j=rng.permutation(n)
            if (j!=np.arange(n)).all():return j
    for h in range(20):
        # Keep word but replace the speaker; keep speaker but break word correspondence.
        for name,t in [('speaker',y[derange(10)]),('shuffle',np.stack([v[derange(8)] for v in y]))]:
            q=protect(cross(t))
            score(name+str(h),q[:,:2])
    print('fold',f,mask.sum(),flush=True)
result={}
for key,stack in scores.items():
    assert len(stack)==3
    s=np.mean(stack,0)
    s=s-np.stack([np.delete(s,i,1).max(1) for i in range(10)],1)
    diag=[]
    for stage,_,b in trials:
        z=s[np.searchsorted(ev,b)]
        row=[]
        for i in range(10):
            pos=z[U[b]==i+1,i]
            neg=np.sort(z[U[b]!=i+1,i])[::-1]
            row.append([np.mean(pos<=neg[int(len(neg)*p)]) for p in (.03,.05)])
        diag.append(row)
    result[key]=np.concatenate([measure(s),np.array([diag[0],np.mean(diag[1:],0)])],2)*100
print('baseline diff',np.max(abs(result['base'][:,:,:5]-np.load('study28/A0_42.npy')[-1]*100)))
assert np.allclose(result['base'][:,:,:5],np.load('study28/A0_42.npy')[-1]*100,atol=.002)
old=json.loads(Path('nap39b/summary.json').read_text())
for key in ('base','audio_2','acc_2','word_2'):assert np.allclose(result[key],old['users'][key],atol=1e-5)
controls={}
for name in ['speaker','shuffle']:
    a=np.stack([result.pop(name+str(i)) for i in range(20)])
    result[name]=a.mean(0)
    controls[name]=a.mean(2).round(6).tolist()
for key,a in result.items():
    print(key,*np.round(a.mean(1)[:,:4].ravel(),3))
assert all(np.isfinite(a).all() for a in result.values())
out.joinpath('summary.json').write_text(json.dumps(dict(audit=audit,users={k:v.round(6).tolist() for k,v in result.items()},controls=controls),separators=(',',':')))
