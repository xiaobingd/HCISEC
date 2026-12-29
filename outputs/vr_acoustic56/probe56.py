"""Run from vr_seen_cross_a0a6, single CPU. No query, calibration or enrollment features used."""
import itertools, json, os, time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
FOLDS=[[0,10,7,13],[15,4,6,2],[5,14,1,11]]
GROUPS=['pitch','periodicity','voiced','spectrum_median','spectrum_iqr']
RANGES=[(0,4),(4,6),(6,7),(7,23),(23,39)]
USERS=np.arange(10)
PAIRS=np.array(list(itertools.combinations(USERS,2)))
def summary(v):
    return np.stack([v[...,i:j].mean(-1) for i,j in RANGES],-1)
def standardize(x):
    sd=x.std(0)
    return x.mean(0),np.where(sd>1e-8,sd,1.)
def probe(z,x,y,omit,wordpair,rng):
    # [word, user, feature]. Predict one user's mean on five other fit words.
    fitw=np.delete(np.arange(8),wordpair)
    fitu=np.delete(USERS,omit)
    def part(a):return a[fitw][:,fitu]
    def gram(a):
        fit=part(a).reshape(48,-1)
        mu,sd=standardize(fit)
        A=(fit-mu)/sd/np.sqrt(fit.shape[1])
        q=a[wordpair][:,omit]
        Q=(q[:,0]-q[:,1])/sd/np.sqrt(fit.shape[1])
        return A@A.T,Q@A.T,A,Q
    zz,zq,Z,Zq=gram(z)
    xx,xq,X,Xq=gram(x)
    f=part(y)
    mu,sd=standardize(f.reshape(48,-1))
    f=(f-mu)/sd
    target=((f.sum(0,keepdims=True)-f)/5).reshape(48,-1)
    target-=target.mean(0)
    test=y[wordpair[::-1]][:,omit]
    truth=(test[:,0]-test[:,1])/sd
    # Models: 0=P0, 1=P1, 2:201=199 word-wise randomizations. Ridge in dual form.
    ix=np.arange(48).reshape(6,8)
    perms=np.concatenate([np.arange(48)[None],rng.permuted(np.broadcast_to(ix,(199,6,8)),axis=2).reshape(199,48)])
    K=np.broadcast_to(zz+np.eye(48),(201,48,48)).copy()
    Q=np.broadcast_to(zq,(201,2,48)).copy()
    K[1:]+=xx[perms[:,:,None],perms[:,None,:]]
    Q[1:]+=xq[:,perms].transpose(1,0,2)
    pred=np.linalg.solve(K,Q.swapaxes(1,2)).swapaxes(1,2)@target
    if omit.tolist()==[0,1]:
        for p,j in [(1,0),(2,1)]:
            b=np.c_[Z,X[perms[j]]]
            v=np.c_[Zq,Xq]@b.T@np.linalg.solve(b@b.T+np.eye(48),target)
            np.testing.assert_allclose(pred[p],v,atol=1e-8)
    # Post-screen diagnostics only. No changes to the decision gate.
    px=xq@np.linalg.solve(xx+np.eye(48),target)
    other=y[wordpair][:,omit]
    oracle=(other[:,0]-other[:,1])/sd
    estimates=np.stack([pred[0],pred[1],px,oracle,pred[2:].mean(0)])
    # Last estimate is a bagged control, distinct from the mean permutation error.
    diag=np.stack([summary(a).mean(1) for a in (
      (estimates-truth)**2,estimates**2,estimates*truth,
      (np.sign(estimates)==np.sign(truth)).astype(float),
      (0.25*estimates-truth)**2)])
    return diag,summary(np.concatenate([(truth[None]-pred)**2,truth[None]**2])).mean(1)
def gain(err):
    return (err[0]-err[1])/np.maximum(err[0],1e-12)
def run():
    rng=np.random.default_rng(5601)
    U,W,O,V=[np.load(k+'.npy') for k in ('user','word','ordinal','valid')]
    raw=np.load('acc.npy',mmap_mode='r')
    ref=np.load('reference_embeddings_private.npz')
    idx=ref['indices']
    assert len(set(zip(U,W,O)))==len(U)
    assert np.array_equal(idx,np.flatnonzero(np.isin(W,np.ravel(FOLDS)))) and len(idx)==621
    u,w=U[idx],W[idx]
    assert V[idx].all() and raw[idx].shape==(621,147,146)
    acc=raw[idx].astype(float)
    X=np.hstack([a for t in [acc]+np.array_split(acc,4,axis=2) for a in (t.mean(2),t.std(2))])
    assert X.shape==(621,1470)
    result=dict(groups=GROUPS,seed=5601,n_permutations=199,users=10,folds=[])
    for fold in range(3):
        words=np.ravel(np.delete(FOLDS,fold,axis=0))
        fit=np.isin(w,words)
        d=np.load(f't_42_{fold}.npz')
        n=np.load(f'normalization_fold{fold}_private.npz')
        assert np.array_equal(n['fit_indices'],idx[fit])
        mask=d['mask']
        assert d['valid'].sum()==620 and np.array_equal(mask,fit&d['valid'])
        for seed in [42,43,44]:
            t=np.load(f't_{seed}_{fold}.npz')
            assert np.array_equal(t['indices'],idx) and np.array_equal(mask,t['mask'])
            np.testing.assert_allclose(d['target'][mask],t['target'][mask])
            assert fit[t['batches']].all() and t['batches'].shape==(500,40)
        # Undo outer-fold normalization before standardizing within each probe fit.
        T=d['target'].astype(float)*d['std']+d['mean']
        sel=[[(w==l)&(u==i+1)&mask for i in USERS] for l in words]
        counts=np.sum(sel,2)
        assert counts.min()>0
        def cells(a):
            digits=np.array([[a[r].mean(0) for r in row] for row in sel])
            assert np.isfinite(digits).all()
            return digits
        Z,X1,Y=map(cells,(ref['embeddings'][fold].astype(float),X,T))
        assert Z.shape==(8,10,192)
        runs=[[probe(Z,X1,Y,pair,wp,rng) for pair in PAIRS] for wp in np.arange(8).reshape(4,2)]
        err=np.array([[v[1] for v in row] for row in runs])
        diagnostics=np.array([[v[0] for v in row] for row in runs]).mean((0,1))
        assert np.isfinite(err).all() and err.shape==(4,45,202,5)
        avg=err.mean((0,1))
        g=gain(avg)
        per_pair=np.array([gain(e.mean(0)) for e in err])
        perm=1-avg[2:-1]/np.maximum(avg[0],1e-12)
        limit=np.quantile(perm.max(1),.95,method='higher')
        passed=(g>limit)&(g>0)&(avg[1]<avg[-1])&((per_pair>0).sum(0)>=3)&(avg[0]>1e-10)
        pick=GROUPS[int(np.where(passed,g,-np.inf).argmax())] if passed.any() else None
        data=dict(fold=fold,word_ids_zero_based=words.tolist(),valid=int(mask.sum()),cell_min=int(counts.min()),cell_max=int(counts.max()),
                  error_zero=avg[-1].tolist(),error_z=avg[0].tolist(),error_zx=avg[1].tolist(),
                  relative_gain=g.tolist(),pair_gain=per_pair.tolist(),perm_mean_gain=perm.mean(0).tolist(),
                  perm_max95=float(limit),perm_max_exceed=((1+(perm.max(1)[:,None]>=g).sum(0))/200).tolist(),
                  pass_groups=np.array(GROUPS)[passed].tolist(),chosen=pick,
                  paired_user_gain={f'U{i+1:02d}':gain(err[:,(PAIRS==i).any(1)].mean((0,1))).tolist() for i in USERS},
                  omit_user_gain={f'U{i+1:02d}':gain(err[:,~(PAIRS==i).any(1)].mean((0,1))).tolist() for i in USERS})
        mse,power,product,direction,shrunk=diagnostics
        np.testing.assert_allclose(mse[:2],avg[:2],atol=1e-8)
        np.testing.assert_allclose(mse,avg[-1]+power-2*product,atol=1e-8)
        data['post_screen']={key:dict(skill_vs_zero=(1-mse[i]/avg[-1]).tolist(),
          cosine=(product[i]/np.sqrt(power[i]*avg[-1])).tolist(),direction_agreement=direction[i].tolist(),
          relative_power=(power[i]/avg[-1]).tolist(),quarter_skill=(1-shrunk[i]/avg[-1]).tolist())
          for i,key in enumerate(['Z','ZX','X','Audio_direct','bagged_permutations'])}
        result['folds'].append(data)
        print('fold',fold,'gain',g.round(4),'positive',(per_pair>0).sum(0),'max95',limit,'selected',pick,flush=True)
    result['continue_training']=sum(f['chosen'] is not None for f in result['folds'])>=2
    Path('acoustic56').mkdir(exist_ok=True)
    Path('acoustic56/screen.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print('continue_training',result['continue_training'])
if __name__=='__main__':run()
