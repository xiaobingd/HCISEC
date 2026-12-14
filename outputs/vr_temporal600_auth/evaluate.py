import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage, signal
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

root = Path(sys.argv[1])
name = 'vr_temporal600_auth'
work = root / 'work' / name
output = root / 'outputs' / name
torch.set_num_threads(4)
sys.path.insert(0, str(root / 'work/legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAudioToAcc

def spec(x):
    f, _, z = signal.stft(x-x.mean(-1, keepdims=True), 1000,
                          nperseg=128, noverlap=118, nfft=512)
    db = 20*np.log10(np.maximum(abs(z[..., (f>=0)&(f<=400), :]), 1e-8))
    return ndimage.zoom(db, (1, 80/db.shape[-2], 80/db.shape[-1]), order=1)

matched = torch.load(root/'work/vr_dualband_clean_detail/clean_detail_inputs.pt',
                     map_location='cpu', weights_only=True)
fit_keys = [s[3:] for s, fit in zip(matched['ids'], matched['train']) if fit]
assert len(fit_keys) == 119 and all(int(s.split('_')[-1]) < 3 for s in fit_keys)
reference = []
for folder in ('vr_esmb_alignment_recut', 'vr_esmb_alignment_recut_u02'):
    with np.load(root/'work'/folder/'recut_private.npz') as data:
        lookup = {s[3:]: i for i,s in enumerate(data['sample_id'])}
        reference.extend(spec(v[:,90:710]) for v in data['acc'][[lookup[k] for k in fit_keys]])
lo, hi = np.quantile(np.stack(reference), [.01,.99])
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

manifest=root/'outputs/vr261119_10x40_raw_acc/mapping_44100/consistent_timebase/aligned_manifest_private.json'
rows=json.loads(manifest.read_text(encoding='utf8'))['records']
groups={}
for r in rows:groups.setdefault(r['record_group'],[]).append(r)

labels=[]; spectra=[]
def stats(z):
    return torch.cat([z.mean(-1),z.std(-1),*(v.mean(-1) for v in z.chunk(4,dim=-1))],dim=1).flatten(1).numpy()
for j,(path,recs) in enumerate(groups.items(),1):
    stem=Path(path)
    # The manifest stores the common host-time interval, so authentication reads ACC only.
    file=stem.with_name(stem.name+'_full_imu.csv')
    imu=np.genfromtxt(file,delimiter=',',names=True)
    host=imu['host_read_perf_counter_s']; t=imu['imu_sample_time']
    end=np.r_[host[1:]!=host[:-1],True]
    offset=np.median(host[end]-t[end])
    valid=imu['offscale_flags']==0
    ts,ix=np.unique(t[valid]+offset,return_index=True)
    values=[imu['accel_'+a][valid][ix] for a in 'xyz']
    z=[]
    for r in recs:
        fields=list(map(int,r['sample_id'].split('_')))
        grid=np.mean(r['imu_interval'])+(np.arange(90,710)-400)/1000
        inner=ts[(ts>=grid[0])&(ts<=grid[-1])]
        if grid[0]<ts[0] or grid[-1]>ts[-1] or len(inner)<2 or np.diff(inner).max()>=.05:
            continue
        z.append(spec(np.stack([np.interp(grid,ts,v) for v in values])))
        labels.append(fields)

    spectra.extend(z)
    if j%80==0:
        print('Read recordings', j, '/', len(groups), flush=True)
u, w, r = np.array(labels).T
assert len(u)==3199 and len(set(zip(u,w,r)))==len(u)
x_input=torch.tensor(np.clip(2*(np.stack(spectra)-lo)/(hi-lo)-1,-1,1),dtype=torch.float32)
del spectra
with np.load(root/'outputs/vr_independent_cycle_p0_p3/all40_registration_only/acc_enrollment_embeddings_private.npz') as old:
    lookup={tuple(map(int,s.split('_'))):i for i,s in enumerate(old['sample_id'])}
    x=old['embedding'][[lookup[key] for key in zip(u,w,r)]]
assert x.shape==(3199,192)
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
        g=Forward(True).eval()
        f=GeneratorAudioToAcc(1,64,3).eval()
        checkpoint=torch.load(root/'checkpoints/vr_dualband_clean_detail'/f'temporal_u{owner}.pt',
                              map_location='cpu',weights_only=True)
        g.load_state_dict(checkpoint['G'])
        f.load_state_dict(checkpoint['F'])
        generated, reconstructed = [], []
        with torch.inference_mode():
            for batch in x_input.split(24):
                audio=g(batch)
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
        (output/'metrics.json').write_text(json.dumps(results,indent=2))
