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


cache={}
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


        cache[owner]=(b,c,d)
        print(f'U{owner:02} feature scores ready',flush=True)

def cut(scores,neg):
    return np.nextafter(np.quantile(scores[neg],.95,method='higher'),np.inf)

def transform(raw, calibration, is_owner, width, weight):
    neg=calibration&~is_owner
    base,gen,cyc=[(v-v[neg].mean())/max(v[neg].std(),1e-8) for v in raw]
    near=1/(1+np.abs(base-cut(base,neg)))
    primary=base+near*(gen-base)/3
    p=primary-cut(primary,neg)
    c=cyc-cut(cyc,neg)
    trigger=(np.abs(p)<=width)&((p>=0)!=(c>=0))
    reviewed=p+weight*np.clip(c,-1,1)*trigger
    return reviewed,trigger

def errors(scores,threshold,mask,is_owner):
    predicted=scores>=threshold
    return (int((mask&~is_owner&predicted).sum()),
            int((mask&is_owner&~predicted).sum()))

# Width and correction size are shared across all ten targets. In calibration
# cross-validation, fit thresholds on one repetition and score the other.
candidates=[(0.,0.)]+[(width,weight) for width in (.1,.25,.5,1.) for weight in (.15,.3,.6)]
development=[]
for width,weight in candidates:
    fa=fr=0
    for owner,raw in cache.items():
        target=u==owner
        for rep in (3,4):
            train=cal&(r!=rep)
            score,_=transform(raw,train,target,width,weight)
            a,b=errors(score,cut(score,train&~target),cal&(r==rep),target)
            fa+=a
            fr+=b
    development.append(dict(width=width,weight=weight,fa=fa,fr=fr))
baseline=development[0]
# Admit only a reduction in cross-validated refusals with no increase in accepts.
allowed=[z for z in development[1:] if z['fa']<=baseline['fa'] and z['fr']<baseline['fr']]
chosen=min(allowed,key=lambda z:(z['fr'],z['fa'],z['width'],z['weight'])) if allowed else baseline

diagnostic=min(development[1:],key=lambda z:(z['fr']+z['fa']/9,z['fa'],z['width'],z['weight']))
results={}
for owner,raw in cache.items():
    who=u==owner
    first,_=transform(raw,cal,who,0.,0.)
    second,trigger=transform(raw,cal,who,chosen['width'],chosen['weight'])
    exploratory,explore_trigger=transform(raw,cal,who,diagnostic['width'],diagnostic['weight'])
    hard_first=first>=cut(first,cal&~who)
    hard_second=second>=cut(second,cal&~who)
    # Descriptive ROC comparison. These query-derived operating points are
    # never used for the locked-threshold evaluation.
    budget=int((query&~who&hard_first).sum())
    fpr,tpr,_=roc_curve(who[query],second[query],drop_intermediate=False)
    rate=budget/int((query&~who).sum())
    matched_frr=float(1-tpr[fpr<=rate+1e-12].max())
    bfpr,btpr,_=roc_curve(who[query],first[query],drop_intermediate=False)
    matching_primary=float(1-btpr[bfpr<=rate+1e-12].max())
    efpr,etpr,_=roc_curve(who[query],exploratory[query],drop_intermediate=False)
    diagnostic_frr=float(1-etpr[efpr<=rate+1e-12].max())
    results[f'U{owner:02}']=dict(diagnostic=metrics(exploratory),
        diagnostic_triggered=int((query&explore_trigger).sum()),
        primary=metrics(first),review=metrics(second),
        review_at_query_primary_far=dict(fa_budget=budget,primary_frr=matching_primary,review_frr=matched_frr,diagnostic_frr=diagnostic_frr),
        triggered=int((query&trigger).sum()),changed=int((query&(hard_first!=hard_second)).sum()))
payload=dict(development=development,chosen=chosen,diagnostic=diagnostic,users=results)
(output/'cycle_review_metrics.json').write_text(json.dumps(payload,indent=2))
print(json.dumps(dict(chosen=chosen,baseline=baseline)),flush=True)



