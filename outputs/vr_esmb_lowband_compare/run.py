import csv, json, sys
from pathlib import Path
import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile
import torch
from torch.nn.functional import l1_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[2]).resolve()
name = 'vr_esmb_lowband_' + sys.argv[1]
sys.path.insert(0, str(root/'work/legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAccToAudio, GeneratorAudioToAcc, DiscriminatorAudio, DiscriminatorAcc
from tools import compute_gradient_penalty
torch.set_num_threads(6)
torch.manual_seed(42)
def spec(x):
    x=x-x.mean(axis=-1,keepdims=True)
    f,_,z=signal.stft(x,1000,nperseg=128,noverlap=118,nfft=512)
    keep=(f>=100)&(f<=400)
    db=20*np.log10(abs(z[:,keep])+1e-8)
    # Model grid only. STFT resolution is determined by the analysis window.
    return ndimage.zoom(db,(1,80/db.shape[-2],80/db.shape[-1]),order=1)

with np.load(root/'work/vr_esmb_alignment_recut/recut_private.npz') as data:
    train=data['train']
    ids=data['sample_id']
    delay=int(data['lag_ms'])*16
    xs=np.stack([spec(v[:,90:710]) for v in data['acc']])
    ys=np.stack([spec(signal.resample_poly(v[None,1440+delay:11360+delay],1,16,axis=-1)) for v in data['audio']])
    if sys.argv[1]=='relative':
        xs=xs-np.quantile(xs[train],.20,axis=(0,3),keepdims=True)
    ys=ys-np.quantile(ys[train],.20,axis=(0,3),keepdims=True)
    audio_bounds=np.quantile(ys[train],[.01,.99])
def scale(a, bounds=None):
    a=np.asarray(a)
    lo,hi=np.quantile(a[train],[.01,.99]) if bounds is None else bounds
    return torch.tensor(np.clip(2*(a-lo)/(hi-lo)-1,-1,1),dtype=torch.float32)
x,y=scale(xs),scale(ys,audio_bounds)
print('prepared',int(train.sum()),int((~train).sum()),flush=True)
g=GeneratorAccToAudio(3,64,1)
f=GeneratorAudioToAcc(1,64,3)
da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True)
dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True)
op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
rng=np.random.default_rng(42)
def score(d,a):
    return d(a).mean()
for step in range(100):
    idx=rng.choice(np.flatnonzero(train),4,replace=False)
    a,b=x[idx],y[idx]
    ab,ba=g(a),f(b)
    dop.zero_grad()
    critic = score(da,ab.detach())-score(da,b)+score(dx,ba.detach())-score(dx,a)
    for d, real, fake in ((da,b,ab),(dx,a,ba)):
        critic=critic+10*compute_gradient_penalty(d,real,fake,'cpu')
    critic.backward()
    dop.step()
    op.zero_grad()
    loss=10*(l1_loss(ab,b)+l1_loss(ba,a)+l1_loss(f(ab),a)+l1_loss(g(ba),b))-score(da,ab)-score(dx,ba)
    loss.backward()
    op.step()
    if (step+1)%10==0: print(step+1,float(loss.detach()),flush=True)
    if step+1 in (20, 50, 100):
        out=root/'outputs'/name
        g.eval()
        f.eval()
        with torch.no_grad():
            xt,yt=x[~train],y[~train]
            pred=torch.cat([g(chunk) for chunk in xt.split(8)])
            rec=torch.cat([f(chunk) for chunk in pred.split(8)])
            avg=y[train].median(dim=0).values.expand_as(yt)
            metrics={'train':int(train.sum()),'held_out':len(yt),'steps':step+1}
            for key, bins in [('100_to_400_Hz',80)]:
                metrics[key]={'generated_l1':float(l1_loss(pred[:,:,:bins],yt[:,:,:bins])),
                              'training_median_l1':float(l1_loss(avg[:,:,:bins],yt[:,:,:bins]))}
            metrics['cycle_acc_l1']=float(l1_loss(rec,xt))
            words=[v.split('_')[1] for v in ids[~train]]
            wrong=[next(j for j,v in enumerate(words) if v==word and j!=i) for i,word in enumerate(words)]
            metrics['wrong_repeat_l1']=float(l1_loss(pred[wrong],yt))
            metrics['correct_beats_wrong']=float(((pred-yt).abs().mean((1,2,3))<(pred[wrong]-yt).abs().mean((1,2,3))).float().mean())
        fig,axes=plt.subplots(4,3,figsize=(11,9),layout='constrained')
        for i,(title,values,top) in enumerate([('Input ACC Z',xt[:,2],500),('Real Audio',yt[:,0],8000),('Generated Audio',pred[:,0],8000),('Cycle ACC Z',rec[:,2],500)]):
            for j in range(3):
                im=axes[i,j].imshow(values[j],origin='lower',aspect='auto',interpolation="nearest",extent=[.09,.71,100,400],vmin=-1,vmax=1,cmap='magma')
                axes[i,j].set(title=f'{title} | clip {j+1}',ylabel='Hz',xlabel='s')
        fig.colorbar(im,ax=axes,label='Training-scaled log magnitude')
        fig.savefig(out/f'heldout_{step+1:03d}_private.png',dpi=150)
        (out/f'metrics_{step+1:03d}.json').write_text(json.dumps(metrics,indent=2))
        torch.save({'G':g.state_dict(),'F':f.state_dict()},root/'checkpoints'/name/f'pilot_{step+1:03d}.pt')
        plt.close(fig)
        print(metrics,flush=True)
        g.train()
        f.train()



