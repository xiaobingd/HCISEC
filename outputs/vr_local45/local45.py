from core import *
out=Path('local45')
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
spec=audio['audio'][:,0].reshape(len(idx),49,4,8).mean(3).transpose(0,2,1)
arms=['A1','A2','global','local','shuffle']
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
    chunks=[]
    def pool(z):
        return torch.cat([z.mean(2),torch.sqrt(z.var(2,unbiased=False)+1e-6)],1)
    def hook(mod,args,z):
        chunks.append(torch.stack([pool(z)]+[pool(t) for t in z.tensor_split(4,2)],1))
    h=m.merge.register_forward_hook(hook)
    encode(m,np.r_[idx,ev],mean,std)
    h.remove()
    features=torch.cat(chunks)
    ok=d['mask'].astype(bool)
    valid=ok&audio['valid']
    target=torch.tensor(d['target']).float()
    L=torch.tensor((spec-spec[valid].mean((0,1)))/spec[valid].std((0,1)).clip(.001)).float()
    for arm in arms:
        dest=out/f'{arm}_{seed}_{fold}.npy'
        if arm in ['A1','A2']:
            np.save(dest,np.load(dest.name))
            continue
        torch.manual_seed(seed)
        net=copy.deepcopy(m.head)
        aux=nn.Linear(64,49)
        pars=[*net.parameters(),*aux.parameters()]
        opt=torch.optim.AdamW(pars,lr=.0003)
        for j in d['batches'][:100]:
            z=net[:2](features[j])
            p=net[2](z[:,0])[ok[j]]
            y=target[j][ok[j]]
            loss=.5*F.huber_loss(p[:,:7],y[:,:7])+.5*F.huber_loss(p[:,7:],y[:,7:])
            if arm!='global':
                t=L[j]
                if arm=='shuffle':t=t[torch.arange(len(j))[:,None],torch.rand(len(j),4).argsort(1)]
                loss=loss+.5*F.huber_loss(aux(z[:,1:])[valid[j]],t[valid[j]])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pars,1,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():h=net[:2](features[:,0]).numpy()
        _,z,_,anchor=space(unit(np.c_[a[held],.5*unit(h[:len(idx)][held])]),unit(np.c_[b,.5*unit(h[len(idx):])]),u[held],w[held])
        ii=np.searchsorted(ev,reg)
        np.save(dest,np.column_stack([dual_column(z,ii[j],anchor[j]) for j in range(10)]))
        print(seed,fold,arm,valid.sum(),len(d['batches'][:100]),flush=True)
 results={}
 for arm in arms:
    s=np.mean([np.load(out/f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
    s=s-np.stack([np.delete(s,i,1).max(1) for i in range(10)],1)
    results[arm]=measure(s)
    print(arm,np.round(results[arm].mean(1)*100,3),flush=True)
 np.save(out/f'm_{seed}.npy',np.stack(list(results.values())))

arr=np.stack([np.load(out/f'm_{s}.npy') for s in (42,43,44)])*100
Path('local45.json').write_text(json.dumps(dict(zip(arms,arr.round(5).transpose(1,0,2,3,4).tolist())),separators=(',',':')))
