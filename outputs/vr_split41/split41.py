from core import *
out=Path('split41')
out.mkdir(exist_ok=True)
keys=['FAR','FRR','HTER','EER','AUC']
def measure(s):
    result=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        result.append([[m[k] for k in keys] for i in range(10) for m in [independent_metrics(U[b]==i+1,s[np.searchsorted(ev,b),i],tau)]])
    return np.array([result[0],np.mean(result[1:],0)])
arms=['id','dual','audio','wrong']
assert V.all()
for seed in (42,43,44):
 for fold in range(3):
    held=np.isin(w,folds[fold])
    d=np.load(f't_{seed}_{fold}.npz')
    J=d['batches'][:200]
    valid=d['mask'].astype(bool)
    assert np.array_equal(idx,d['indices']) and not held[J].any() and not held[valid].any()
    a=ref['embeddings'][fold].astype(float)
    b=np.load(f'ref{fold}.npy').astype(float)
    n=np.load(f'normalization_fold{fold}_private.npz')
    assert np.array_equal(n['fit_indices'],idx[~held])
    X=torch.tensor((raw[np.r_[idx,ev]]-n['mean'][None,:,None])/n['std'][None,:,None],dtype=torch.float32)
    X=F.avg_pool1d(X,10,10,ceil_mode=True).transpose(1,2).contiguous()
    Y=np.zeros((len(u),39))
    donor=np.arange(len(u))
    rng=np.random.default_rng(seed*10+fold)
    for user in USERS:
        j=np.flatnonzero(valid&(u==user))
        y=d['target'][j]
        Y[j]=y-y.mean(0)
        for k in j:donor[k]=rng.choice(j[w[j]!=w[k]])
    Y/=Y[valid].std(0).clip(.001)
    assert (u[valid]==u[donor[valid]]).all() and (w[valid]!=w[donor[valid]]).all()
    def probe(z,label,group):
        z=z[held]
        l,g=label[held],group[held]
        classes=np.unique(l)
        acc=[]
        for v in np.unique(g):
            centers=unit(np.stack([z[(l==k)&(g!=v)].mean(0) for k in classes]))
            acc.append(np.mean(classes[(z[g==v]@centers.T).argmax(1)]==l[g==v]))
        return np.mean(acc)*100
    for arm in arms:
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(147,48),nn.GELU(),nn.Linear(48,32),nn.GELU())
        hi,hc,head,aux=nn.Linear(64,64),nn.Linear(64,32),nn.Linear(64,10,bias=False),nn.Linear(32,39)
        pars=list(nn.ModuleList([net,hi,hc,head,aux]).parameters())
        opt=torch.optim.AdamW(pars,lr=.001,foreach=False)
        def enc(x):
            h=net(x)
            h=torch.cat([h.mean(1),h.std(1)],1)
            return F.normalize(hi(h),dim=1),F.normalize(hc(h),dim=1)
        target=torch.tensor(Y[donor] if arm=='wrong' else Y,dtype=torch.float32)
        for j in J:
            z,c=enc(X[j])
            same=torch.tensor(u[j,None]==u[j])
            word=torch.tensor(w[j,None]==w[j])
            assert (same&~word).sum()==80 and (~same&word).sum()==720
            def contrast(h,p):
                logits=(h@h.T*10).fill_diagonal_(-1e4)
                return logits.logsumexp(1).mean()-logits[p].mean()
            loss=F.cross_entropy(16*z@F.normalize(head.weight,dim=1).T,torch.tensor(u[j]-1,dtype=torch.long))+.1*contrast(z,same&~word)
            if arm!='id':
                cross=(z-z.mean(0)).T@(c-c.mean(0))/40
                loss=loss+.1*contrast(c,word&~same)+cross.square().sum()
            if arm in ('audio','wrong'):
                loss=loss+F.huber_loss(aux(c)[valid[j]],target[j][valid[j]])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pars,1,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():h,c=[t.numpy() for t in enc(X)]
        probes=[probe(t[:len(idx)],l,g) for t in (h,c) for l,g in [(u,w),(w,u)]]
        np.save(out/f'p_{arm}_{seed}_{fold}.npy',probes)
        dest=out/f'{arm}_{seed}_{fold}.npy'
        _,z,_,anchor=space(unit(np.c_[a[held],.5*h[:len(idx)][held]]),unit(np.c_[b,.5*h[len(idx):]]),u[held],w[held])
        ii=np.searchsorted(ev,reg)
        np.save(dest,np.column_stack([dual_column(z,ii[j],anchor[j]) for j in range(10)]))
        print(seed,fold,arm,np.round(probes,2),len(J),flush=True)
 results={}
 for arm in arms:
    s=np.mean([np.load(out/f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
    s=s-np.stack([np.delete(s,i,1).max(1) for i in range(10)],1)
    results[arm]=measure(s)
    print(arm,np.round(results[arm].mean(1)*100,3),flush=True)
 np.save(out/f'm_{seed}.npy',np.stack(list(results.values())))
