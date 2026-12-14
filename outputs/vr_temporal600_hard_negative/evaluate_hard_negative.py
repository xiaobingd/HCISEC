import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import sys
class Forward(nn.Module):
    def __init__(self,low):
        super().__init__()
        self.low=low
        def branch(n):
            return nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
                nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d((n,80)),
                nn.Flatten(1,2),nn.Conv1d(n*16,48,3,padding=1))
        self.movement=branch(5)
        self.vibration=branch(10)
        self.merge=nn.Conv1d(96,96,1)
        self.attn=nn.MultiheadAttention(96,4,batch_first=True)
        self.norm=nn.LayerNorm(96)
        self.decoder=nn.Sequential(nn.Conv1d(96,128,5,padding=2),nn.SiLU(),
            nn.Conv1d(128,80,3,padding=1),nn.Tanh())
        t=torch.arange(80)
        self.register_buffer('local',(t[:,None]-t).abs()>4)
    def forward(self,x):
        lo,hi=x[:,:,:20],x[:,:,20:]
        if not self.low:
            lo=torch.zeros_like(lo)
        h=self.merge(torch.cat([self.movement(lo),self.vibration(hi)],1)).transpose(1,2)
        z,_=self.attn(h,h,h,attn_mask=self.local,need_weights=False)
        return self.decoder(self.norm(h+z).transpose(1,2)).unsqueeze(1)



root=Path(__file__).resolve().parent
if len(sys.argv)>1:
    local=Path(sys.argv[1])
    output=local/'outputs/vr_temporal600_hard_negative'
    input_path=local/'work/vr_temporal600_auth_ten/acc_eval_private.npz'
    checkpoint_dir=local/'checkpoints/vr_dualband_clean_detail'
else:
    output=root
    input_path=root/'acc_eval_private.npz'
    checkpoint_dir=root
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
owners=[i for i in range(1,11) if (checkpoint_dir/f'temporal_u{i}.pt').exists()]
if not owners:
    raise RuntimeError('No temporal checkpoints found')
with np.load(input_path) as data:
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
def score(z, leave_one_out=False):
    cells=np.array([[z[np.flatnonzero((u==i)&(w==j)&fit)[np.argmin(r[(u==i)&(w==j)&fit])]] for j in range(40)] for i in range(1,11)])
    assert np.isfinite(cells).all()
    d=(cells-cells.mean(1,keepdims=True)).reshape(400,-1)
    _,s,v=np.linalg.svd(d,full_matrices=False)
    corr=(1/np.sqrt(1+s*s/(np.sum(s*s)/z.shape[1]))-1)[:,None]*v
    z=unit(z+(z@v.T)@corr)
    p=np.array([unit(np.stack([z[fit&(w==j)&(u==i)].mean(0) for i in range(1,11)])) for j in range(40)])
    scores=np.einsum('nd,nkd->nk',z,p[w])
    if leave_one_out:
        for i in np.flatnonzero(fit):
            peers=fit&(w==w[i])&(u==u[i])&(r!=r[i])
            scores[i,u[i]-1]=z[i]@unit(z[peers].mean(0))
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

def rescale_train(s,negative):
    center=s[negative].mean()
    scale=max(s[negative].std(),1e-8)
    return (s-center)/scale,scale

def train_head(feature,g_base,fused_mining,mode):
    positive=np.flatnonzero(fit&who)
    negative=np.flatnonzero(fit&~who)
    tau=np.quantile(g_base[negative],.95)
    rng=np.random.default_rng(42)
    hard={}
    normal={}
    for word in range(40):
        ids=negative[w[negative]==word]
        normal[word]=ids
        hard[word]=ids[np.argsort(-fused_mining[ids],kind='stable')[:int(np.ceil(.10*len(ids)))]]
    x=torch.as_tensor(feature,dtype=torch.float32)
    raw=torch.as_tensor(g_base,dtype=torch.float32)
    torch.manual_seed(42)
    # A small bounded residual head on generated-Audio statistics.
    head=nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1,bias=False))
    nn.init.zeros_(head[-1].weight)
    optim=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.01)
    for _ in range(150):
        pi=rng.choice(positive,32,replace=True)
        ni=np.asarray([rng.choice(hard[w[p]] if mode!='P2' and j<16 else normal[w[p]])
                       for j,p in enumerate(pi)])
        delta_pos=.75*torch.tanh(head(x[pi]).squeeze(1))
        delta_neg=.75*torch.tanh(head(x[ni]).squeeze(1))
        current_pos=raw[pi]+delta_pos
        current_neg=raw[ni]+delta_neg
        loss=torch.relu(.5+current_neg-current_pos).mean()+delta_pos.square().mean()
        if mode=='P4':
            loss=loss+.5*torch.relu(current_neg-tau).square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    with torch.no_grad():
        return (.75*torch.tanh(head(x).squeeze(1))).numpy()

def fuse(b,c):
    base,gen=norm(b),norm(c)
    near=1/(1+np.abs(base-threshold(base)))
    return base+near*(gen-base)/3
results={}
with threadpool_limits(4):
    for owner in owners:
        print(f'U{owner:02} extracting',flush=True)
        who=u==owner
        g=Forward(True).to(device).eval()

        checkpoint=torch.load(checkpoint_dir/f'temporal_u{owner}.pt',
                              map_location='cpu',weights_only=True)
        g.load_state_dict(checkpoint['G'])

        generated = []
        with torch.inference_mode():
            for batch in x_input.split(24):
                audio=g(batch.to(device))
                generated.append(stats(audio))

        b=score(x)
        gen=np.concatenate(generated)

        standardized=StandardScaler().fit(gen[fit&who]).transform(gen)
        feature=unit(standardized)
        c=score(feature)



        train_neg=fit&~who
        acc_reg=score(x,leave_one_out=True)
        gen_reg=score(feature,leave_one_out=True)
        reg_base,_=rescale_train(acc_reg,train_neg)
        reg_audio,scale=rescale_train(gen_reg,train_neg)
        reg_cut=np.quantile(reg_base[train_neg],.95)
        mining=reg_base+(reg_audio-reg_base)/(3*(1+np.abs(reg_base-reg_cut)))
        arms={'P0': calibration_metrics(fuse(b,c))}
        # Diagnostic threshold comparison plus three matched-budget projection heads.
        for mode in ('P2','P3','P4'):
            delta=train_head(feature,reg_audio,mining,mode)
            arms[mode]=calibration_metrics(fuse(b,c+delta*scale))
        results[f'U{owner:02}']=arms
        print(f'U{owner:02} complete',flush=True)
        path=output/'hard_negative_metrics.json'
        path.with_suffix('.tmp').write_text(json.dumps(results,indent=2))
        path.with_suffix('.tmp').replace(path)



