import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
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

class Forward2D(nn.Module):
    def __init__(self):
        super().__init__()
        def block(ci,co):
            return nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.GroupNorm(4,co),nn.SiLU())
        self.lo=nn.Sequential(block(3,24),block(24,24))
        self.hi=nn.Sequential(block(3,24),block(24,24))
        self.context=nn.MultiheadAttention(24,4,batch_first=True)
        self.decode=nn.Sequential(block(49,32),block(32,24),nn.Conv2d(24,1,3,padding=1),nn.Tanh())
        t=torch.arange(80)
        self.register_buffer('mask',(t[:,None]-t).abs()>4)
        self.register_buffer('coord',torch.linspace(-1,1,80)[None,None,:,None])
    def forward(self,x):
        h=torch.cat([self.lo(x[:,:,:20]),self.hi(x[:,:,20:])],2)
        t=h.mean(2).transpose(1,2)
        c,_=self.context(t,t,t,attn_mask=self.mask,need_weights=False)
        c=c.transpose(1,2).unsqueeze(2).expand(-1,-1,h.shape[2],-1)
        return self.decode(torch.cat([h,c,self.coord.expand(len(x),1,-1,x.shape[-1])],1))
alphas=(.05,.03,.01,.005)

def calibration_metrics(z):
    pos=query&who
    neg=query&~who
    cz=z[cal&~who]
    grid={}
    for target in alphas:
        cut=np.nextafter(np.quantile(cz,1-target,method='higher'),np.inf)
        fa=int((z[neg]>=cut).sum())
        fr=int((z[pos]<cut).sum())
        grid[str(target)]=dict(fa=fa,fr=fr,far=fa/int(neg.sum()),frr=fr/int(pos.sum()),
                              hter=(fa/int(neg.sum())+fr/int(pos.sum()))/2)
    fpr,tpr,_=roc_curve(who[query],z[query],drop_intermediate=False)
    roc=dict(far_at_frr_5=float(fpr[tpr>=.95-1e-12].min()))
    roc.update({f'frr_at_far_{target}':float(1-tpr[fpr<=target+1e-12].max()) for target in (.01,.03,.05)})
    return dict(main=metrics(z),grid=grid,roc=roc)

results={}
with threadpool_limits(4):
    for arm in ('temporal','spatial','spatial_detail'):
      results[arm]={}
      for owner in (1,2):
        who=u==owner
        g=(Forward(True) if arm=='temporal' else Forward2D()).cuda().eval()
        f=GeneratorAudioToAcc(1,64,3).cuda().eval()
        checkpoint=torch.load(root/'outputs/vr_dualband_clean_detail'/f'{arm}_u{owner}.pt',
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
        branches=dict(acc192=base,fixed_gen=.75*base+.25*ga,
                      cycle_acc=.75*base+.25*ca, fixed_dual=.75*base+.125*ga+.125*ca,
                      dynamic_gen=base+near*(ga-base)/3)
        results[arm][f'U{owner:02}']={name:calibration_metrics(score) for name,score in branches.items()}
        (output/'spatial_auth_metrics.json').write_text(json.dumps(results,indent=2))
        print(arm,owner,flush=True)

