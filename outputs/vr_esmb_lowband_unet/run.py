import sys,json
from pathlib import Path
import numpy as np
from scipy import signal,ndimage
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1])
name='vr_esmb_lowband_unet'
out=root/'outputs'/name
torch.set_num_threads(5)
d=np.load(root/'work/vr_esmb_alignment_recut/recut_private.npz')
train=d['train']
delay=int(d['lag_ms'])*16
ids=d['sample_id']
def spectrum(x):
    f,t,z=signal.stft(x-x.mean(axis=-1,keepdims=True),1000,nperseg=128,noverlap=118,nfft=512)
    keep=(f>=100)&(f<=400)
    return f[keep],t+.09,20*np.log10(abs(z[...,keep,:])+1e-8)
hz,t,a=spectrum(d['acc'][:,:,90:710])
_,_,b=spectrum(signal.resample_poly(d['audio'][:,None,1440+delay:11360+delay],1,16,axis=-1))
b=b-np.quantile(b[train],.20,axis=(0,3),keepdims=True)
def scaled(v):
    lo,hi=np.quantile(v[train],[.01,.99])
    return np.clip(2*(v-lo)/(hi-lo)-1,-1,1)
x=torch.tensor(scaled(a),dtype=torch.float32)
y=torch.tensor(scaled(b),dtype=torch.float32)
# Derive activity exclusively from target Audio in training. Thresholds are frozen.
frame=y.mean(2)
quiet,weak=np.quantile(frame[train],[.35,.60])
active=(frame>quiet).float()
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())
        self.e=block(3,16)
        self.mid=nn.Sequential(block(16,24),block(24,16))
        self.dec=block(32,16)
        self.output=nn.Conv2d(16,1,1)
        self.activity=nn.Conv2d(16,1,1)
    def forward(self,x):
        skip=self.e(x)
        z=self.mid(F.avg_pool2d(skip,2))
        z=F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        z=self.dec(torch.cat([skip,z],dim=1))
        return self.output(z).tanh(),self.activity(z).mean(2)
pred={}
for arm in ('unet','unet_activity'):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    net=UNet()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for step in range(100):
        idx=rng.choice(np.flatnonzero(train),4,replace=False)
        est,logit=net(x[idx])
        err=(est-y[idx]).abs()
        loss=err.mean()
        if arm=='unet_activity':
            silence_over=(est-y[idx]).relu()*(1-active[idx][:,:,None,:])
            loss=loss+.5*silence_over.mean()+.2*F.binary_cross_entropy_with_logits(logit,active[idx])
        opt.zero_grad();loss.backward();opt.step()
    net.eval()
    with torch.inference_mode():
        pred[arm]=torch.cat([net(v)[0] for v in x[~train].split(8)])
    torch.save(net.state_dict(),root/'checkpoints'/name/(arm+'.pt'))
    print(arm,'complete',flush=True)
# Replay the archived CycleGAN. Undo its scaling/background before applying native target scaling.
sys.path.insert(0,str(root/'work/legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAccToAudio
ck=torch.load(root/'checkpoints/vr_esmb_lowband_raw/pilot_100.pt',map_location='cpu',weights_only=True)
g=GeneratorAccToAudio(3,64,1).eval()
g.load_state_dict(ck['G'])
def resize(v,h,w):
    return ndimage.zoom(v,(1,1,h/v.shape[-2],w/v.shape[-1]),order=1)
raw_b=spectrum(signal.resample_poly(d['audio'][:,None,1440+delay:11360+delay],1,16,axis=-1))[2]
b80=resize(raw_b,80,80)
floor80=np.quantile(b80[train],.20,axis=(0,3),keepdims=True)
clo,chi=np.quantile((b80-floor80)[train],[.01,.99])
with torch.inference_mode():
    cy=torch.cat([g(v) for v in torch.tensor(scaled(resize(a,80,80))[~train],dtype=torch.float32).split(8)]).numpy()
native_floor=np.quantile(raw_b[train],.20,axis=(0,3),keepdims=True)
lo,hi=np.quantile(b[train],[.01,.99])
physical=resize((cy+1)*(chi-clo)/2+clo+floor80,len(hz),len(t))
pred['cycle']=torch.from_numpy(np.clip(2*(physical-native_floor-lo)/(hi-lo)-1,-1,1)).float()
target=y[~train]
pred['median']=y[train].median(0).values.expand_as(target)
words=[v.split('_')[1] for v in ids[~train]]
wrong=[next(j for j,v in enumerate(words) if j!=i and v==w) for i,w in enumerate(words)]
quiet_mask=(frame[~train]<=quiet)[:,:,None,:].expand_as(target)
weak_mask=((frame[~train]>quiet)&(frame[~train]<=weak))[:,:,None,:].expand_as(target)
results={}
for k,v in pred.items():
    error=(v-target).abs()
    wrong_error=(v[wrong]-target).abs()
    results[k]=dict(l1=float(error.mean()),quiet_over=float((v-target).relu()[quiet_mask].mean()),
                    weak_l1=float(error[weak_mask].mean()),wrong_l1=float(wrong_error.mean()),
                    wins=int((error.mean((1,2,3))<wrong_error.mean((1,2,3))).sum()))
(out/'metrics.json').write_text(json.dumps(results,indent=2))
fig,ax=plt.subplots(3,4,figsize=(12,7),sharex=True,sharey=True,layout='constrained')
for col,(title,z) in enumerate([('Recorded audio',target),('CycleGAN',pred['cycle']),('Paired U-Net',pred['unet']),('U-Net + activity',pred['unet_activity'])]):
    for j in range(3):
        u=ax[j,col]
        im=u.pcolormesh(t,hz,z[j,0],shading='nearest',cmap='magma',vmin=-1,vmax=1)
        if j==0:u.set_title(title)
        if col==0:u.set_ylabel(f'Window {j+1} (Hz)')
        if j==2:u.set_xlabel('Time (s)')
fig.colorbar(im,ax=ax,label='Training-normalized log magnitude above background')
fig.savefig(out/'heldout_private.png',dpi=180)
print(json.dumps(results),flush=True)

