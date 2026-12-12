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

root = Path(sys.argv[1]).resolve()
name = 'vr_esmb_frontend_pilot'
sys.path.insert(0, str(root/'work/legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAccToAudio, GeneratorAudioToAcc, DiscriminatorAudio, DiscriminatorAcc
from tools import compute_gradient_penalty
torch.set_num_threads(6)
torch.manual_seed(42)
records = json.loads((root/'outputs/vr261119_10x40_raw_acc/mapping_44100/consistent_timebase/aligned_manifest_private.json').read_text(encoding='utf8'))['records']
rows = [r for r in records if r['sample_id'].startswith('01_') and r['repeat_id'] in (1,2,3,4,5)]
def spec(x, fs, win, hop):
    x = x - x.mean(axis=-1, keepdims=True)
    _, _, z = signal.stft(x, fs, nperseg=win, noverlap=win-hop, boundary=None, padded=False)
    db = 20*np.log10(abs(z)+1e-8)
    return ndimage.zoom(db,(1,80/db.shape[-2],80/db.shape[-1]),order=1)
xs, ys, train = [], [], []
cache = {}
for r in rows:
    stem = Path(r['record_group'])
    if stem not in cache:
        cache[stem] = np.genfromtxt(stem.with_name(stem.name+'_full_imu.csv'),delimiter=',',names=True)
    raw = cache[stem]
    imu, host = raw['imu_sample_time'], raw['host_read_perf_counter_s']
    ends = np.r_[host[1:] != host[:-1], True]
    offset = np.median(host[ends]-imu[ends])
    valid = raw['offscale_flags']==0
    t, ind = np.unique(imu[valid]+offset, return_index=True)
    lo, hi = r['imu_interval']
    grid = (lo+hi)/2 + (np.arange(800)-400)/1000
    if grid[0]<t[0] or grid[-1]>t[-1] or np.diff(t[(t>=grid[0])&(t<=grid[-1])]).max()>.05:
        continue
    x = np.stack([np.interp(grid,t,raw['accel_'+a][valid][ind]) for a in 'xyz'])
    fs, y = wavfile.read(r['audio_file'])
    assert fs == 48000 and y.dtype == np.int16
    y = signal.resample_poly((y if y.ndim==1 else y[:,0]).astype(float)/32768,1,3)
    if len(y)<12800:
        pad = 12800-len(y)
        y = np.pad(y,(pad//2,pad-pad//2))
    start = (len(y)-12800)//2
    xs.append(spec(x,1000,128,10))
    ys.append(spec(y[None,start:start+12800],16000,512,160))
    train.append(r['repeat_id']<=3)
train=np.array(train)
def scale(a):
    a=np.asarray(a)
    lo,hi=np.quantile(a[train],[.01,.99])
    return torch.tensor(np.clip(2*(a-lo)/(hi-lo)-1,-1,1),dtype=torch.float32)
x,y=scale(xs),scale(ys)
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
for step in range(40):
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
out=root/'outputs'/name
g.eval()
f.eval()
with torch.no_grad():
    xt,yt=x[~train],y[~train]
    pred=g(xt)
    rec=f(pred)
    avg=y[train].median(dim=0).values.expand_as(yt)
    metrics={'train':int(train.sum()),'held_out':len(yt),'steps':40}
    for key, bins in [('full',80),('below_2kHz',20),('below_500Hz',5)]:
        metrics[key]={'generated_l1':float(l1_loss(pred[:,:,:bins],yt[:,:,:bins])),
                      'training_median_l1':float(l1_loss(avg[:,:,:bins],yt[:,:,:bins]))}
    metrics['cycle_acc_l1']=float(l1_loss(rec,xt))
fig,axes=plt.subplots(4,3,figsize=(11,9),layout='constrained')
for i,(title,values,top) in enumerate([('Input ACC Z',xt[:,2],500),('Real Audio',yt[:,0],8000),('Generated Audio',pred[:,0],8000),('Cycle ACC Z',rec[:,2],500)]):
    for j in range(3):
        im=axes[i,j].imshow(values[j],origin='lower',aspect='auto',extent=[0,.8,0,top],vmin=-1,vmax=1,cmap='magma')
        axes[i,j].set(title=f'{title} | clip {j+1}',ylabel='Hz',xlabel='s')
fig.colorbar(im,ax=axes,label='Training-scaled log magnitude')
fig.savefig(out/'heldout_private.png',dpi=150)
(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
torch.save({'G':g.state_dict(),'F':f.state_dict()},root/'checkpoints'/name/'pilot.pt')
print(metrics,flush=True)


