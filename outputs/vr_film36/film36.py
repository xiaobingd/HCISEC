from core import *
out=Path('film36')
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
arms=['id','reg','film','acc','wrong','code']
for seed in (42,43,44):
 for fold in range(3):
    held=np.isin(w,folds[fold])
    d=np.load(f't_{seed}_{fold}.npz')
    assert np.array_equal(idx,d['indices']) and not held[d['batches']].any()
    valid=(~held)&np.isfinite(v).all(1)
    a=ref['embeddings'][fold].astype(float)
    b=np.load(f'ref{fold}.npy').astype(float)
    x=np.vstack((a,b))
    X=torch.tensor((x-a[~held].mean(0))/a[~held].std(0).clip(.0001),dtype=torch.float32)
    N=np.c_[np.ones(len(u)),v[:,3:]]
    y=v[:,:3]-N@np.linalg.lstsq(N[valid],v[valid,:3],rcond=None)[0]
    rng=np.random.default_rng(seed*10+fold)
    donor=np.arange(len(u))
    for k in np.unique(w[valid]):
        j=np.flatnonzero(valid&(w==k))
        for h in j: donor[h]=rng.choice(j[u[j]!=u[h]])
    assert (u[valid]!=u[donor[valid]]).all()
    acc=raw[idx].reshape(len(idx),3,-1).std(2)
    code=rng.normal(size=(11,3))[u]
    for arm in arms:
        dest=out/f'{arm}_{seed}_{fold}.npy'
        if dest.exists(): continue
        t=dict(acc=acc,wrong=y[donor],code=code).get(arm,y)
        Y=torch.tensor(np.where(valid[:,None],(t-t[valid].mean(0))/t[valid].std(0).clip(.00001),0),dtype=torch.float32)
        torch.manual_seed(seed)
        net=nn.ModuleList([nn.Sequential(nn.Linear(192,64),nn.GELU()),nn.Linear(64,3),nn.Linear(3,128),nn.Linear(64,64),nn.Linear(64,10,bias=False)])
        nn.init.zeros_(net[2].weight)
        nn.init.zeros_(net[2].bias)
        def forward(q):
            h=net[0](q)
            pred=net[1](h)
            if arm!='reg':
                g,r=net[2](pred).chunk(2,1)
                h=h*(1+g)+r
            return F.normalize(net[3](h),dim=1),pred
        opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,foreach=False)
        for j in d['batches']:
            z,p=forward(X[j])
            loss=F.cross_entropy(16*z@F.normalize(net[4].weight,dim=1).T,torch.tensor(u[j]-1,dtype=torch.long))
            if arm!='id':loss=loss+F.huber_loss(p[valid[j]],Y[j][valid[j]])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():h=forward(X)[0].numpy()
        _,z,_,anchor=space(unit(np.c_[a[held],.5*h[:len(idx)][held]]),unit(np.c_[b,.5*h[len(idx):]]),u[held],w[held])
        ii=np.searchsorted(ev,reg)
        np.save(dest,np.column_stack([dual_column(z,ii[j],anchor[j]) for j in range(10)]))
        print(seed,fold,arm,valid.sum(),len(d['batches']),flush=True)
 results={}
 for arm in arms:
    s=np.mean([np.load(out/f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
    s=s-np.stack([np.delete(s,i,1).max(1) for i in range(10)],1)
    results[arm]=measure(s)
    print(arm,np.round(results[arm].mean(1)*100,3),flush=True)
 np.save(out/f'm_{seed}.npy',np.stack(list(results.values())))
