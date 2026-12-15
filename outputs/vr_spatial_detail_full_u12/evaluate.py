import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from train_detail_ten import Forward2D, GeneratorAudioToAcc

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


results={}
with threadpool_limits(4):
    for owner in (1,2):
        who=u==owner
        g=Forward2D().cuda().eval()
        f=GeneratorAudioToAcc(1,64,3).cuda().eval()
        checkpoint=torch.load(root/'detail_full200'/f'spatial_detail_u{owner}.pt',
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
        results[f'U{owner:02}']=dict(acc192=metrics(b), generated_audio=metrics(.75*norm(b)+.25*norm(c)),
            cycle_acc=metrics(.75*norm(b)+.25*norm(d)),dual=metrics(.75*norm(b)+.125*norm(c)+.125*norm(d)))
        print(f'U{owner:02}',json.dumps(results[f'U{owner:02}']),flush=True)
        (output/'detail_full_u12_metrics.json').write_text(json.dumps(results,indent=2))




