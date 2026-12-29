from core import *
keys=['FAR','FRR','HTER','EER','AUC']
ii=np.searchsorted(ev,reg)
c=np.searchsorted(ev,cal)
test=np.searchsorted(ev,q)
out=Path('tas50_private')
out.mkdir(exist_ok=True)
def get(a,b,held):
    _,z,_,anchor=space(a,b,u[held],w[held])
    ps=[]
    for j in range(10):
        means=z[ii[j]].mean(1)
        p=unit(means)
        comb=np.array([[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]])
        k=np.argmax([p[a]@p[b]+p[c]@p[d] for (a,b),(c,d) in comb])
        ps.append(unit(unit(means[comb[k]].mean(1))+anchor[j]))
    return z,np.array(ps)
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
            z,p=get(x,y,held)
            assert np.allclose((z@p.reshape(20,-1).T).reshape(len(ev),10,2).max(2),np.load(f'{arm}_{seed}_{f}.npy'),atol=1e-6)
            np.savez(out/f'{arm}_{seed}_{f}.npz',z=z,p=p)
        print(seed,f,flush=True)
