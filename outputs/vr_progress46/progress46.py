from core import *
out=Path('progress46')
out.mkdir(exist_ok=True)
keys=['FAR','FRR','HTER','EER','AUC']
def measure(s):
    result=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        result.append([[m[k] for k in keys] for i in range(10) for m in [independent_metrics(U[b]==i+1,s[np.searchsorted(ev,b),i],tau)]])
    return np.array([result[0],np.mean(result[1:],0)])

audio=np.load('fit_audio_spectra_private.npz')
assert np.array_equal(audio['indices'],idx) and V[idx].all()
assert V[ev].all()
S=audio['audio'][:,0].astype(float)
assert np.isfinite(S[audio['valid']]).all()
S[~audio['valid']]=0
energy=S[:,7:40].mean(1)
floor=np.quantile(energy,.2,axis=1,keepdims=True)
mass=np.clip((energy-floor)/(np.quantile(energy,.9,axis=1,keepdims=True)-floor).clip(.01),0,1)+.1
def build_weights(m):
    edge=np.c_[np.zeros(len(idx)),m.cumsum(1)]/m.sum(1,keepdims=True)
    q=np.arange(4)[None,:,None]/4
    weight=4*np.maximum(0,np.minimum(edge[:,None,1:],q+.25)-np.maximum(edge[:,None,:-1],q))
    assert np.allclose(weight.sum(2),1)
    grid=np.linspace(.13,2.87,32)
    interp=np.maximum(0,1-abs((grid[:,None]-(.05+np.arange(146)*.02))/.02))
    W=weight@interp
    assert np.allclose(W.sum(2),1)
    return torch.tensor(W).float(),weight@S.transpose(0,2,1)
fixed=build_weights(np.ones_like(mass))
adaptive=build_weights(mass)
arms=['A1','A2','global','fixed','progress','shuffle']
steps=25
for seed in (42,43,44):
 for fold in range(3):
    held=np.isin(w,folds[fold])
    d=np.load(f't_{seed}_{fold}.npz')
    assert np.array_equal(idx,d['indices']) and not held[d['batches']].any() and not held[d['mask']].any()
    n=np.load(f'normalization_fold{fold}_private.npz')
    assert np.array_equal(n['fit_indices'],idx[~held])
    mean,std=n['mean'][None,:,None],n['std'][None,:,None]
    a=ref['embeddings'][fold].astype(float)
    b=np.load(f'ref{fold}.npy').astype(float)
    m=ResidualPredictor(64,True)
    m.load_state_dict(load(f'tdnn_s{seed}_f{fold}_private.pt'))
    m.eval()
    X=torch.tensor((raw[idx]-mean)/std)
    mask=torch.tensor(V[idx])
    ok=d['mask'].astype(bool)
    valid=ok&audio['valid']
    target=torch.tensor(d['target']).float()
    for arm in arms:
        dest=out/f'{arm}_{seed}_{fold}.npy'
        if dest.exists():continue
        if arm in ['A1','A2']:
            np.save(dest,np.load(dest.name))
            continue
        Wt,spec=fixed if arm=='fixed' else adaptive
        L=torch.tensor((spec-spec[valid].mean((0,1)))/spec[valid].std((0,1)).clip(.001)).float()
        torch.manual_seed(seed)
        net=copy.deepcopy(m).train()
        aux=nn.Linear(64,49)
        pars=[*net.parameters(),*aux.parameters()]
        opt=torch.optim.AdamW(pars,lr=.00003)
        features=[]
        hook=net.merge.register_forward_hook(lambda mod,args,z:features.append(z))
        for j in d['batches'][:steps]:
            p=net(X[j],mask[j])[ok[j]]
            h=features.pop().transpose(1,2)
            y=target[j][ok[j]]
            loss=.5*F.huber_loss(p[:,:7],y[:,:7])+.5*F.huber_loss(p[:,7:],y[:,7:])
            if arm!='global':
                t=L[j]
                if arm=='shuffle':t=t[torch.arange(len(j))[:,None],torch.rand(len(j),4).argsort(1)]
                avg=Wt[j]@h
                sd=((Wt[j]@h.square()-avg.square()).clamp_min(0)+1e-6).sqrt()
                loc=aux(net.head[:2](torch.cat([avg,sd],2)))
                loss=loss+.5*F.huber_loss(loc[valid[j]],t[valid[j]])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pars,1,error_if_nonfinite=True)
            opt.step()
        hook.remove()
        net.head[2]=nn.Identity()
        left,right=[unit(encode(net.eval(),j,mean,std)) for j in (idx[held],ev)]
        _,z,_,anchor=space(unit(np.c_[a[held],.5*left]),unit(np.c_[b,.5*right]),u[held],w[held])
        ii=np.searchsorted(ev,reg)
        np.save(dest,np.column_stack([dual_column(z,ii[j],anchor[j]) for j in range(10)]))
        print(seed,fold,arm,valid.sum(),steps,time.time(),flush=True)
 results={}
 for arm in arms:
    s=np.mean([np.load(out/f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
    s=s-np.stack([np.delete(s,i,1).max(1) for i in range(10)],1)
    results[arm]=measure(s)
    print(arm,np.round(results[arm].mean(1)*100,3),flush=True)
 np.save(out/f'm_{seed}.npy',np.stack(list(results.values())))

arr=np.stack([np.load(out/f'm_{s}.npy') for s in (42,43,44)])*100
Path('progress46.json').write_text(json.dumps(dict(zip(arms,arr.round(5).transpose(1,0,2,3,4).tolist())),separators=(',',':')))
