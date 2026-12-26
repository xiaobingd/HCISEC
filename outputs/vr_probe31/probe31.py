from core import *
out=Path('probe31')
out.mkdir(exist_ok=True)
assert V.all()
for seed in (42,43,44):
 for fold in range(3):
    held=np.isin(w,folds[fold])
    d=np.load(f't_{seed}_{fold}.npz')
    n=np.load(f'normalization_fold{fold}_private.npz')
    assert np.array_equal(n['fit_indices'],idx[~held]) and not held[d['batches']].any() and not held[d['mask']].any()
    mean,std=n['mean'][None,:,None],n['std'][None,:,None]
    a=ref['embeddings'][fold][held].astype(float)
    b=np.load(f'ref{fold}.npy').astype(float)
    y=torch.tensor(d['target'],device='cuda')
    rng=np.random.default_rng(seed+fold*100)
    thin=np.zeros(len(idx),bool)
    for i in USERS:
        ids=np.where((u==i)&d['mask'])[0]
        thin[rng.choice(ids,round(len(ids)*483/1199),False)]=True
    for arm in ['full','thin','time','grid','both']:
        dest=out/f'{arm}_{seed}_{fold}.npy'
        if dest.exists():continue
        mask=thin if arm in ['thin','both'] else d['mask'].astype(bool)
        X=torch.tensor((raw[np.r_[idx,ev]]-mean)/std,device='cuda')
        if arm in ['time','grid','both']:
            X=F.interpolate(X.reshape(-1,3,49,146),size=(49 if arm=='time' else 80,80),mode='bilinear',align_corners=False,antialias=True).flatten(1,2)
        torch.manual_seed(seed)
        net=ResidualPredictor(64,True)
        if X.shape[1]!=147:net.stem[0]=nn.Conv1d(240,64,3,padding=1)
        net.cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
        valid=torch.ones(40,X.shape[-1],dtype=torch.bool,device='cuda')
        for j in d['batches']:
            ok=mask[j]
            if not ok.any():continue
            pred=net(X[j],valid)[ok]
            t=y[j[ok]]
            loss=.5*(F.huber_loss(pred[:,:7],t[:,:7])+F.huber_loss(pred[:,7:],t[:,7:]))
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
