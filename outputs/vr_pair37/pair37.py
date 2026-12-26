from core import *
out=Path('pair37')
out.mkdir(exist_ok=True)
keys=['FAR','FRR','HTER','EER','AUC']
def measure(s):
    result=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        result.append([[m[k] for k in keys] for i in range(10) for m in [independent_metrics(U[b]==i+1,s[np.searchsorted(ev,b),i],tau)]])
    return np.array([result[0],np.mean(result[1:],0)])
import base64,zlib
v=np.frombuffer(zlib.decompress(base64.b64decode(Path('film36.b64').read_bytes())),dtype='<f4').reshape(len(idx),6)
assert np.isfinite(v).all(1).sum()==606
arms=['base','random','acc','audio','wrong']
assert V.all()
for seed in (42,43,44):
 for fold in range(3):
    held=np.isin(w,folds[fold])
    d=np.load(f't_{seed}_{fold}.npz')
    J=d['batches'][:250]
    assert np.array_equal(idx,d['indices']) and not held[J].any()
    valid=(~held)&np.isfinite(v).all(1)
    a=ref['embeddings'][fold].astype(float)
    b=np.load(f'ref{fold}.npy').astype(float)
    N=np.c_[np.ones(len(u)),v[:,3:]]
    y=v[:,:3]-N@np.linalg.lstsq(N[valid],v[valid,:3],rcond=None)[0]
    y=np.nan_to_num((y-y[valid].mean(0))/y[valid].std(0))
    rng=np.random.default_rng(seed*10+fold)
    donor=np.arange(len(u))
    for k in np.unique(w[valid]):
        j=np.flatnonzero(valid&(w==k))
        for h in j: donor[h]=rng.choice(j[u[j]!=u[h]])
    assert (u[valid]!=u[donor[valid]]).all()
    n=np.load(f'normalization_fold{fold}_private.npz')
    assert np.array_equal(n['fit_indices'],idx[~held])
    X=torch.tensor((raw[np.r_[idx,ev]]-n['mean'][None,:,None])/n['std'][None,:,None],dtype=torch.float32)
    X=F.avg_pool1d(X,10,10,ceil_mode=True).transpose(1,2).contiguous()
    same=u[J][:,:,None]==u[J][:,None,:]
    word=w[J][:,:,None]==w[J][:,None,:]
    eligible=valid[J][:,None,:]
    pos=same&~word&eligible
    neg=~same&word&eligible
    rep=same&word&~np.eye(40,dtype=bool)
    assert (rep.sum(2)==1).all() and not ((J[:,:,None]==J[:,None,:])&rep).any()
    keep=valid[J]&pos.any(2)&neg.any(2)
    def distance(t):
        r=t[J]
        return ((r[:,:,None]-r[:,None,:])**2).sum(-1)
    for arm in arms:
        dest=out/f'{arm}_{seed}_{fold}.npy'
        if dest.exists():continue
        if arm=='acc':cost=1-a[J]@a[J].transpose(0,2,1)
        elif arm=='audio':cost=distance(y)
        elif arm=='wrong':cost=distance(y[donor])
        else:cost=rng.random(pos.shape)
        p,r=[torch.tensor(np.where(m,cost,np.inf).argmin(2)) for m in (pos,neg)]
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(147,48),nn.GELU(),nn.Linear(48,32),nn.GELU())
        head=nn.Linear(64,10,bias=False)
        pars=list(net.parameters())+list(head.parameters())
        opt=torch.optim.AdamW(pars,lr=.001,foreach=False)
        def enc(x):
            h=net(x)
            return F.normalize(torch.cat([h.mean(1),h.std(1)],1),dim=1)
        i=torch.arange(40)
        for step,j in enumerate(J):
            z=enc(X[j])
            sim=z@z.T
            loss=F.cross_entropy(16*z@F.normalize(head.weight,dim=1).T,torch.tensor(u[j]-1,dtype=torch.long))
            loss=loss+.1*(1-sim[i,torch.tensor(rep[step].argmax(1))]).mean()
            if arm!='base':
                delta=sim[i,r[step]]-sim[i,p[step]]
                loss=loss+.1*F.softplus((delta[keep[step]]+.1)*10).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pars,1,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():h=enc(X).numpy()
        _,z,_,anchor=space(unit(np.c_[a[held],.5*h[:len(idx)][held]]),unit(np.c_[b,.5*h[len(idx):]]),u[held],w[held])
        ii=np.searchsorted(ev,reg)
        np.save(dest,np.column_stack([dual_column(z,ii[j],anchor[j]) for j in range(10)]))
        print(seed,fold,arm,keep.mean(),len(J),flush=True)
 results={}
 for arm in arms:
    s=np.mean([np.load(out/f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
    s=s-np.stack([np.delete(s,i,1).max(1) for i in range(10)],1)
    results[arm]=measure(s)
    print(arm,np.round(results[arm].mean(1)*100,3),flush=True)
 np.save(out/f'm_{seed}.npy',np.stack(list(results.values())))
