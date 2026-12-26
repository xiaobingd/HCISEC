from core import *
out=Path('duration33')
out.mkdir(exist_ok=True)
keys=['FAR','FRR','HTER','EER','AUC']
def measure(s):
    result=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        result.append([[m[k] for k in keys] for i in range(10) for m in [independent_metrics(U[b]==i+1,s[np.searchsorted(ev,b),i],tau)]])
    return np.array([result[0],np.mean(result[1:],0)])
assert V.all()
def score(a,b,held):
    _,z,_,anchor=space(a,b,u[held],w[held])
    ii=np.searchsorted(ev,reg)
    return np.column_stack([dual_column(z,ii[j],anchor[j]) for j in range(10)])
def embed(m,j):
    with torch.no_grad():
        return np.concatenate([m(v,torch.ones(v.shape[0],v.shape[-1],device='cuda',dtype=torch.bool)).cpu().numpy() for v in j.split(64)])
X=torch.tensor(raw[ev],device='cuda')
energy=X.reshape(-1,3,49,146)[:,:,9:40].exp().mean((1,2))
modes={}
for ms in (3000,2500,2000,1500,1000,620):
    L=(ms-100)//20+1
    modes['first'+str(ms)]=X[:,:,:L]
    if L<146:
        t=energy.unfold(1,L,1).sum(-1).argmax(1)
        modes['peak'+str(ms)]=X.gather(2,(t[:,None,None]+torch.arange(L,device='cuda')).expand(-1,147,-1))
ir=np.searchsorted(ev,reg.ravel())
for seed in (42,43,44):
    pred={(k,a):[] for k in modes for a in ['A0','A1','A2','A4']}
    for f in range(3):
        held=np.isin(w,folds[f])
        n=np.load(f'normalization_fold{f}_private.npz')
        assert np.array_equal(n['fit_indices'],idx[~held])
        mean,std=[torch.tensor(n[k],device='cuda')[None,:,None] for k in ('mean','std')]
        net=IdentityEncoder(8)
        net.load_state_dict(load(f'reference_fold{f}_private.pt')['model'])
        net.cuda().eval()
        a=ref['embeddings'][f][held].astype(float)
        inputs={k:(v-mean)/std for k,v in modes.items()}
        b={k:embed(net,v).astype(float) for k,v in inputs.items()}
        for k,v in b.items():
            v[ir]=b['first3000'][ir]
            pred[k,'A0'].append(score(a,v,held))
        for arm in ['A1','A2','A4']:
            m=ResidualPredictor(64,True)
            m.load_state_dict(load(f'tdnn_s{seed}_f{f}_private.pt' if arm=='A2' else f'{arm}_{seed}_{f}.pt'))
            m.head[2]=nn.Identity()
            m.cuda().eval()
            h=unit(embed(m,(torch.tensor(raw[idx[held]],device='cuda')-mean)/std))
            for k,v in inputs.items():
                g=unit(embed(m,v))
                if k=='first3000':registration=g[ir].copy()
                g[ir]=registration
                pred[k,arm].append(score(unit(np.c_[a,.5*h]),unit(np.c_[b[k],.5*g]),held))
        print(seed,f,flush=True)
    for (k,arm),v in pred.items():
        s=np.mean(v,0)
        s-=np.stack([np.delete(s,j,1).max(1) for j in range(10)],1)
        a=measure(s)
        if k=='first3000':print('diff',arm,np.abs(a-np.load(f'study28/{arm}_{seed}.npy')[-1]).max(),flush=True)
        np.save(out/f'{k}_{arm}_{seed}.npy',a)
