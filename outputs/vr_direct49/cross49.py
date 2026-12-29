from core import *
keys=['FAR','FRR','HTER','EER','AUC']
ii=np.searchsorted(ev,reg)
c=np.searchsorted(ev,cal)
test=np.searchsorted(ev,q)
ans={}
def get(a,b,held):
    _,z,_,anchor=space(a,b,u[held],w[held])
    def dual(v,h):
        return np.column_stack([dual_column(v,ii[j],h[j]) for j in range(10)])
    def single(v):
        return v@unit(v[ii].mean((1,2))).T
    return np.stack([single(b),single(z),dual(z,anchor*0),dual(z,anchor)])
def evaluate(s):
    result=[]
    for mode in ('all','out'):
        rows=[[] for _ in USERS]
        for omit in ([0] if mode=='all' else USERS):
            mask=(U[cal,None]!=USERS)&(U[cal,None]!=omit)&(USERS!=omit)
            tau=np.nextafter(np.quantile(s[c][mask],.95,method='higher'),np.inf)
            for i in USERS:
                if i==omit:continue
                keep=(U[q]==i)|(U[q]==omit)|(omit==0)
                rows[i-1].append((U[q][keep]==i,s[test[keep],i-1]-tau))
        v=[]
        for row in rows:
            truth,margin=map(np.concatenate,zip(*row))
            m=independent_metrics(truth,margin,0)
            v.append([m[k]*100 for k in keys])
        result.append(v)
    return np.array(result)
for seed in [42,43,44]:
    bank={k:[] for k in ('A0','A1','A2')}
    for f in range(3):
        held=np.isin(w,folds[f])
        a=ref['embeddings'][f][held].astype(float)
        b=np.load(f'ref{f}.npy').astype(float)
        n=np.load(f'normalization_fold{f}_private.npz')
        assert np.array_equal(n['fit_indices'],idx[~held])
        for arm in bank:
            x,y=a,b
            if arm!='A0':
                m=ResidualPredictor(64,True)
                m.load_state_dict(load(f'A1_{seed}_{f}.pt' if arm=='A1' else f'tdnn_s{seed}_f{f}_private.pt'))
                m.head[2]=nn.Identity()
                l,r=[unit(encode(m.eval(),j,n['mean'][None,:,None],n['std'][None,:,None])) for j in (idx[held],ev)]
                x,y=unit(np.c_[a,.5*l]),unit(np.c_[b,.5*r])
            scores=get(x,y,held)
            assert np.allclose(scores[-1],np.load(f'{arm}_{seed}_{f}.npy'),atol=1e-6)
            bank[arm].append(scores)
        print(seed,f,flush=True)
    for arm,t in bank.items():
        for name,s in zip(['raw','white','dual','anchor'],np.mean(t,0)):
            ans.setdefault(arm+'_'+name,[]).append(evaluate(s))
for k,v in ans.items():
    a=np.array(v)
    print(k,a.mean((0,2)).round(3))
    ans[k]=dict(users=a.mean(0).round(4).tolist(),seeds=a.mean(2).round(4).tolist())
Path('cross49.json').write_text(json.dumps(ans,separators=(',',':')))
