from core import *
out=Path('ratio34')
out.mkdir(exist_ok=True)
assert V.all()
power=np.exp(raw[idx].reshape(-1,3,49,146)).sum(1)
freq=np.arange(1,50)*10
edges=np.linspace(50,490,17)
S=np.log(np.stack([power[:,(freq>=lo)&(freq<hi)].sum(1) for lo,hi in zip(edges[:-1],edges[1:])],1).clip(1e-18))
S=np.median(S-S.mean(1,keepdims=True),2)
S-=S.mean(1,keepdims=True)
for seed in (42,43,44):
 for fold in range(3):
    held=np.isin(w,folds[fold])
    d=np.load(f't_{seed}_{fold}.npz')
    n=np.load(f'normalization_fold{fold}_private.npz')
    assert np.array_equal(n['fit_indices'],idx[~held]) and not held[d['batches']].any() and not held[d['mask']].any()
    mean,std=n['mean'][None,:,None],n['std'][None,:,None]
    a=ref['embeddings'][fold][held].astype(float)
    b=np.load(f'ref{fold}.npy').astype(float)
    mask=d['mask'].astype(bool)
    L=(d['target']*d['std']+d['mean'])[:,7:23]
    L=L-L.mean(1,keepdims=True)
    X=torch.tensor((raw[np.r_[idx,ev]]-mean)/std,device='cuda')
    for arm in ('acc','paired','window','person'):
        dest=out/f'{arm}_{seed}_{fold}.npy'
        if dest.exists():continue
        t=S.copy()
        if arm!='acc':
            j=np.flatnonzero(mask) if arm=='paired' else d['P5_donor' if arm=='window' else 'P4_donor'][mask]
            assert mask[j].all() and (w[j]==w[mask]).all() and ((u[j]==u[mask])==(arm!='person')).all()
            if arm!='paired':assert (j!=np.flatnonzero(mask)).all()
            t[mask]-=L[j]
        y=torch.tensor((t-t[mask].mean(0))/t[mask].std(0).clip(.001),device='cuda')
        torch.manual_seed(seed)
        net=ResidualPredictor(64,True)
        net.head[2]=nn.Linear(64,16)
        net.cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
        valid=torch.ones(40,X.shape[-1],dtype=torch.bool,device='cuda')
        for j in d['batches']:
            ok=mask[j]
            if not ok.any():continue
            pred=net(X[j],valid)[ok]
            t=y[j[ok]]
            loss=F.huber_loss(pred,t)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
        net.eval()
        net.head[2]=nn.Identity()
        with torch.no_grad():
            h=unit(torch.cat([net(v,valid[:len(v)]) for v in X.split(40)]).cpu().numpy())
        _,z,_,anchor=space(unit(np.c_[a,.5*h[:len(idx)][held]]),unit(np.c_[b,.5*h[len(idx):]]),u[held],w[held])
        ii=np.searchsorted(ev,reg)
        np.save(dest,np.column_stack([dual_column(z,ii[j],anchor[j]) for j in range(10)]))
        print(seed,fold,arm,mask.sum(),flush=True)
