import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from train_ten import Forward, GeneratorAudioToAcc

root=Path(__file__).resolve().parent
output=root
with np.load(root/'acc_eval_private.npz') as data:
    u,w,r,x=data['u'],data['w'],data['r'],data['acc192']
    x_input=torch.from_numpy(data['spectrogram'])

def stats(z):
    segments=[part.mean(-1) for part in z.chunk(4,dim=-1)]
    return torch.cat([z.mean(-1),z.std(-1),*segments],dim=1).flatten(1).cpu().numpy()
cal=(r>=3)&(r<5)
query=r>=5
fit=r<3
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def score(z):
    cells=np.array([[z[np.flatnonzero((u==i)&(w==j)&fit)[np.argmin(r[(u==i)&(w==j)&fit])]] for j in range(40)] for i in range(1,11)])
    assert np.isfinite(cells).all()
    d=(cells-cells.mean(1,keepdims=True)).reshape(400,-1)
    _,s,v=np.linalg.svd(d,full_matrices=False)
    corr=(1/np.sqrt(1+s*s/(np.sum(s*s)/z.shape[1]))-1)[:,None]*v
    z=unit(z+(z@v.T)@corr)
    p=np.array([unit(np.stack([z[fit&(w==j)&(u==i)].mean(0) for i in range(1,11)])) for j in range(40)])
    scores=np.einsum('nd,nkd->nk',z,p[w])
    return scores[:,owner-1]-np.delete(scores,owner-1,axis=1).max(1)
def norm(z):
    neg=z[cal&~who]
    return (z-neg.mean())/max(neg.std(),1e-8)
def metrics(z):
    cut=np.nextafter(np.quantile(z[cal&~who],.95,method='higher'),np.inf)
    pos=query&who;neg=query&~who
    fa=int((z[neg]>=cut).sum());fr=int((z[pos]<cut).sum())
    far=fa/neg.sum();frr=fr/pos.sum()
    fpr,tpr,_=roc_curve(who[query],z[query])
    i=np.argmin(abs(fpr+tpr-1))
    return dict(far=far,frr=frr,hter=(far+frr)/2,eer=(fpr[i]+1-tpr[i])/2,
                auc=roc_auc_score(who[query],z[query]),fa=fa,fr=fr,genuine=int(pos.sum()),impostor=int(neg.sum()))



def threshold(z):
    return np.nextafter(np.quantile(z[cal&~who],.95,method='higher'),np.inf)

def conditional_residual(target, *references):
    background=cal&~who
    design=np.column_stack((np.ones(len(target)),*references))
    fitted=design[background]
    # Ridge shrinkage on centered, calibration-scaled reference scores.
    penalty=np.diag([0.0]+[0.1]*len(references))
    weights=np.linalg.solve(fitted.T@fitted/len(fitted)+penalty,
                            fitted.T@target[background]/len(fitted))
    residual=target-design@weights
    return residual/ max(residual[background].std(),1e-8)

def corrections(reference, candidate):
    m=query
    old_ok=((reference>=threshold(reference))==who)
    new_ok=((candidate>=threshold(candidate))==who)
    return {split:{'fixed':int((m&sel&~old_ok&new_ok).sum()),
                   'introduced':int((m&sel&old_ok&~new_ok).sum())}
            for split,sel in (('genuine',who),('impostor',~who))}

def overlap(reference, first, second):
    m=query
    old_ok=((reference>=threshold(reference))==who)
    f=(first>=threshold(first))==who
    s=(second>=threshold(second))==who
    return {split:{'fixed_by_both':int((m&sel&~old_ok&f&s).sum()),
                   'fixed_by_generated_only':int((m&sel&~old_ok&f&~s).sum()),
                   'fixed_by_cycle_only':int((m&sel&~old_ok&~f&s).sum())}
            for split,sel in (('genuine',who),('impostor',~who))}
results={}
with threadpool_limits(4):
    for owner in range(1,11):
        who=u==owner
        g=Forward(True).cuda().eval()
        f=GeneratorAudioToAcc(1,64,3).cuda().eval()
        checkpoint=torch.load(root/f'temporal_u{owner}.pt',
                              map_location='cpu',weights_only=True)
        g.load_state_dict(checkpoint['G'])
        f.load_state_dict(checkpoint['F'])
        generated, reconstructed = [], []
        with torch.inference_mode():
            for batch in x_input.split(24):
                audio=g(batch.cuda())
                generated.append(stats(audio))
                reconstructed.append(stats(f(audio)))
        b=score(x)
        gen=np.concatenate(generated)
        cyc=np.concatenate(reconstructed)
        c=score(unit(StandardScaler().fit(gen[fit&who]).transform(gen)))
        d=score(unit(StandardScaler().fit(cyc[fit&who]).transform(cyc)))

        base,ga,ca=norm(b),norm(c),norm(d)
        near=1/(1+np.abs(base-threshold(base)))
        # At the pure-ACC boundary, apply the previous relative branch weights.
        # Outside that region, attenuate the auxiliary correction continuously.
        fixed_gen=.75*base+.25*ga
        fixed_cycle=.75*base+.25*ca
        fixed_dual=.75*base+.125*ga+.125*ca
        dynamic_gen=base+near*(ga-base)/3
        dynamic_dual=base+near*((ga-base)+(ca-base))/6
        gen_unique=conditional_residual(ga,base)
        cycle_unique=conditional_residual(ca,base,ga)
        residual_gen=base+near*np.clip(gen_unique,-3,3)/3
        residual_dual=residual_gen+near*np.clip(cycle_unique,-3,3)/6
        scores=dict(acc192=base,fixed_gen=fixed_gen,fixed_cycle=fixed_cycle,fixed_dual=fixed_dual,
                    dynamic_gen=dynamic_gen,dynamic_dual=dynamic_dual,residual_gen=residual_gen,
                    residual_dual=residual_dual)
        results[f'U{owner:02}']=dict(metrics={k:metrics(v) for k,v in scores.items()},
            corrections={k:corrections(base,v) for k,v in scores.items() if k!='acc192'},
            unique_fixes=overlap(base,fixed_gen,fixed_cycle))
        print(f'U{owner:02} complete',flush=True)
        path=output/'dynamic_ten_metrics.json'
        path.with_suffix('.tmp').write_text(json.dumps(results,indent=2))
        path.with_suffix('.tmp').replace(path)

