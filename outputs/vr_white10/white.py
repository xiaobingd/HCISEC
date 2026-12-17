from pathlib import Path
import sys,time,torch,numpy as np
from torch import nn
D=Path('/root/vr_fullband_resume_42522')
sys.path.insert(0,str(D))
W=D/'work'
P=W/'vr_stop6'
sys.path.insert(0,str(W/'legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAudioToAcc
torch.set_num_threads(3)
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
torch.set_num_threads(4)
def stats(z):
    return torch.cat([z.mean(-1),z.std(-1),*(v.mean(-1) for v in z.chunk(4,-1))],1).flatten(1).numpy()
def read(f):
    return torch.load(f,map_location='cpu',weights_only=True)
"""Frozen feature audit. All inputs private, output aggregates only."""
from pathlib import Path
import numpy as np
import json, time
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

D=Path('/root/vr_fullband_resume_42522')
P=D/'work/vr_stop6'
O=D/'outputs/vr_stop6'
data=np.load(D/'acc_eval_private.npz')
u,w,r,x=[data[k] for k in ('u','w','r','acc192')]
assert len(set(zip(u,w,r)))==len(u)==3199 and set(r)==set(range(8))
import sys
test=True
mask=(r<5)|test
u,w,r,x=[v[mask] for v in (u,w,r,x)]
fit=r<3
cal=(r>=3)&(r<5)
q=r>=5
assert q.sum()==1200*test
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
from torch.nn import functional as F
torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32=False
out=Path(__file__).parent
T=torch.from_numpy(data['spectrogram']).cuda()

def embed(z):
    return torch.cat([z.mean(-1),z.std(-1),*(i.mean(-1) for i in z.chunk(4,-1))],1).flatten(1)

from train_detail_full import DiscriminatorAudio,DiscriminatorAcc,compute_gradient_penalty,detail
from sklearn.linear_model import LogisticRegression


def score(z):
    cells=z[first]
    a=(cells-cells.mean(1,keepdims=True)).reshape(len(ids)*40,-1)
    _,s,v=np.linalg.svd(a,full_matrices=False)
    corr=(1/np.sqrt(1+s*s/(np.sum(s*s)/z.shape[1]))-1)[:,None]*v
    z=unit(z+(z@v.T)@corr)
    p=np.array([unit(np.stack([z[fit&(w==j)&(u==i)].mean(0) for i in ids])) for j in range(40)])
    scores=np.einsum('nd,nkd->nk',z,p[w])
    k=ids.index(owner)
    return scores[:,k]-np.delete(scores,k,axis=1).max(1)
def norm(s):
    t=s[bg]
    return (s-t.mean())/max(t.std(),1e-8)
def evaluate(scores):
    cut=np.quantile(scores[bg],.95,method='higher')
    fp,tp,_=roc_curve(who[q],scores[q],drop_intermediate=False)
    eer=np.interp(0,fp+tp-1,fp)
    return [int((scores[q&~known]>cut).sum()),int((scores[q&who]<=cut).sum()),int((scores[q&~who]>cut).sum()),round(float(eer),6)]
def pool(t):
    return torch.cat([t.mean((2,3)),t.std((2,3))],1)
outcomes={}
for owner in range(1,11):
    label=f'U{owner:02d}'
    who=u==owner
    others=np.random.default_rng(2027).permutation(np.unique(u[~who]))
    known=~np.isin(u,others[:3])
    dest=out/(label+'.json')
    while not dest.exists():
        time.sleep(10)
    row=json.loads(dest.read_text())
    weights=read(out/(label+'.pt'))
    g=Forward2D().cuda()
    f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda()
    g.load_state_dict(weights['g']);f.load_state_dict(weights['f'])
    da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).cuda()
    da.load_state_dict(weights['da'])
    g.eval();f.eval();da.eval()
    batch=[]
    def capture(module,args):
        batch.append(pool(args[0][:,:48]))
    handle=g.decode.register_forward_pre_hook(capture)
    chunks=[]
    with torch.no_grad():
        for v in T.split(32):
            y=g(v)
            cy=f(y)
            _,fs=da.discriminators[0](y,return_feats=True)
            chunks.append((embed(y),embed(cy),pool(fs[-1]),batch.pop()))
    handle.remove()
    Y,C,H,B=[torch.cat(p).cpu().numpy() for p in zip(*chunks)]

    feats={k:unit(StandardScaler().fit(z[fit&who]).transform(z)) for k,z in dict(GA=Y,CA=C,Critic=H,Encoder=B,Output=np.c_[Y,C],CriticCycle=np.c_[H,C]).items()}
    outcomes[label]={}
    for mode in ['closed','isolated']:
        ids=list(np.unique(u if mode=='closed' else u[known]))
        bg=(cal if mode=='closed' else (r==3)&known)&~who
        first=np.array([[np.flatnonzero(fit&(u==i)&(w==j))[np.argmin(r[fit&(u==i)&(w==j)])] for j in range(40)] for i in ids])
        assert np.all(fit[first])
        scores={'ACC':score(x)}
        for k,z in feats.items():
            scores[k]=score(z)
            scores['ACC+'+k]=.75*norm(scores['ACC'])+.25*norm(scores[k])
        scores['ACC+GA_CA']=.75*norm(scores['ACC'])+.125*(norm(scores['GA'])+norm(scores['CA']))
        outcomes[label][mode]={k:evaluate(v) for k,v in scores.items()}
    print(label,outcomes[label]['closed']['ACC'],flush=True)
    (out/'white10.json').write_text(json.dumps(outcomes))
print('complete')
