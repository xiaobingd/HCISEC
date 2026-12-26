from core import *
out=Path('study28')
out.mkdir(exist_ok=True)
keys=['FAR','FRR','HTER','EER','AUC']
def measure(s):
    result=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        result.append([[m[k] for k in keys] for i in range(10) for m in [independent_metrics(U[b]==i+1,s[np.searchsorted(ev,b),i],tau)]])
    return np.array([result[0],np.mean(result[1:],0)])
def score(a,b,held):
    _,z,_,anchor=space(a,b,u[held],w[held])
    ii=np.searchsorted(ev,reg)
    def cos(v):return v@unit(v[ii].mean((1,2))).T
    def dual(h):return np.column_stack([dual_column(z,ii[j],h[j]) for j in range(10)])
    return np.stack([cos(b),cos(z),dual(anchor*0),dual(anchor),dual(anchor)])
for seed in [42,43,44]:
    pred={a:[] for a in ['A0','A1','A2','A3','A4']}
    for fold in range(3):
        held=np.isin(w,folds[fold])
        d=np.load(f't_{seed}_{fold}.npz')
        assert not held[d['mask']].any() and not held[d['batches']].any()
        n=np.load(f'normalization_fold{fold}_private.npz')
        assert np.array_equal(n['fit_indices'],idx[~held])
        mean,std=n['mean'][None,:,None],n['std'][None,:,None]
        net=IdentityEncoder(8)
        ck=load(f'reference_fold{fold}_private.pt')
        assert set(ck['fit_words'])==set(w[~held])
        net.load_state_dict(ck['model'])
        a,b=ref['embeddings'][fold][held].astype(float),encode(net.eval(),ev,mean,std)
        pred['A0'].append(score(a,b,held))
        for arm in ['A1','A2','A3','A4']:
            m=ResidualPredictor(64,True)
            m.load_state_dict(load(f'tdnn_s{seed}_f{fold}_private.pt' if arm=='A2' else f'{arm}_{seed}_{fold}.pt'))
            m.head[2]=nn.Identity()
            h1,h2=[unit(encode(m.eval(),j,mean,std)) for j in (idx[held],ev)]
            pred[arm].append(score(unit(np.c_[a,.5*h1]),unit(np.c_[b,.5*h2]),held))
    for arm,v in pred.items():
        s=np.mean(v,0)
        for j in (0,1,2,4):
            s[j]=s[j]-np.stack([np.delete(s[j],i,1).max(1) for i in range(10)],1)
        a=np.stack([measure(b) for b in s])
        old=json.loads(Path(f'{arm}_{seed}.json').read_text())
        prev=np.array([[[r[k] for k in keys] for r in old[i:i+10]] for i in range(0,50,10)])
        diff=np.max(np.abs(a[-1]-np.array([prev[0],prev[1:].mean(0)])))
        print(seed,arm,diff,flush=True)
        assert diff<1e-5
        np.save(out/f'{arm}_{seed}.npy',a)
