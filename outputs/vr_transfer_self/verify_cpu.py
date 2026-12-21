from pathlib import Path
import sys,time,torch,numpy as np
from torch import nn
D=Path('/root/vr_fullband_resume_42522')
sys.path.insert(0,str(D))
W=D/'work'
P=W/'vr_stop6'
sys.path.insert(0,str(W/'legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAudioToAcc
torch.set_num_threads(1)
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
torch.set_num_threads(1)
from torch.nn import functional as F
from train_detail_full import DiscriminatorAudio,DiscriminatorAcc,compute_gradient_penalty,detail
torch.set_num_threads(1)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=False
out=Path(__file__).parent
def embed(z):
    return torch.cat([z.mean(-1),z.std(-1),*(i.mean(-1) for i in z.chunk(4,-1))],1).flatten(1)
def center(z):
    return z.mean(0),z.std(0).clamp_min(.04)
def project(v,ref):
    return F.normalize((v-ref[0])/ref[1],dim=1)
def response(y,c):
    return torch.cat([project(embed(y),refa),project(embed(c),refx)],1)*.70710678
import time
chunks=[]
for i in range(1,11):
    with np.load(out/f'private{i}.npz') as d:
        chunks.append((d['x'],np.full(len(d['x']),i),d['w'],d['r']))
x,u,w,r=map(np.concatenate,zip(*chunks))
T=torch.tensor(x,dtype=torch.float32,device='cpu')/127.5-1
del chunks,x
W=torch.tensor(w,device='cpu')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
import json
with np.load(D/'acc_eval_private.npz') as d:
    index={tuple(key):i for i,key in enumerate(zip(d['u'],d['w'],d['r']))}
    assert len(index)==len(T)==3199
    raw=d['acc192'][[index[key] for key in zip(u,w,r)]]
fit=r<3
q=r>=5
ids=range(1,11)
first=np.array([[np.flatnonzero(fit&(u==i)&(w==j))[np.argmin(r[fit&(u==i)&(w==j)])] for j in range(40)] for i in ids])
def unit(z):return z/np.maximum(1e-12,np.linalg.norm(z,axis=-1,keepdims=True))
def score(z):
    cells=z[first]
    a=(cells-cells.mean(1,keepdims=True)).reshape(400,-1)
    _,s,v=np.linalg.svd(a,full_matrices=False)
    z=unit(z+(z@v.T)@((1/np.sqrt(1+s*s/(s@s/z.shape[1]))-1)[:,None]*v))
    p=np.array([unit(np.stack([z[fit&(w==j)&(u==i)].mean(0) for i in ids])) for j in range(40)])
    t=np.einsum('nd,nkd->nk',z,p[w])
    return np.stack([t[:,i]-np.delete(t,i,axis=1).max(1) for i in range(10)])
acc=score(raw)
def norm(s):return (s-s[bg].mean())/max(s[bg].std(),1e-8)
def metrics(s):
    cut=np.quantile(s[bg],.95,method='higher')
    fp,tp,_=roc_curve(who[q],s[q],drop_intermediate=False)
    return [int((s[q&~who]>cut).sum()),int((s[q&who]<=cut).sum()),round(float(np.interp(0,fp+tp-1,fp)),6)]
results=json.loads((out/'transfer_public.json').read_text())
with torch.inference_mode():
    for arm in ['P4']:
        for owner in [int(sys.argv[1])]:
            who=u==owner
            bg=(r>=3)&(r<5)&~who
            assert bg.sum()==720
            a=acc[owner-1]
            row=results.setdefault(f'U{owner:02d}',{'ACC':metrics(a)})
            path=out/f'{arm}_{owner}.pt'
            while not path.exists():time.sleep(4)
            state=torch.load(path,map_location='cpu',weights_only=True)
            g=Forward2D().cpu()
            f=GeneratorAudioToAcc(1,64,3,upsample='resize').cpu()
            g.load_state_dict(state['g']);f.load_state_dict(state['f'])
            g.eval();f.eval()
            lo,hi=state['bounds'].tolist()
            pairs=[]
            for j,batch in enumerate(T.split(4)):
                if j%100==0:print(owner,j*4,"/3199",flush=True)
                y=g((2*(batch-lo)/(hi-lo)-1).clamp(-1,1))
                pairs.append((embed(y),embed(f(y))))
            def branch(z):
                z=torch.cat(z).cpu().numpy()
                return score(unit(StandardScaler().fit(z[fit&who]).transform(z)))[owner-1]
            y,c=map(branch,zip(*pairs))
            row[arm]={k:metrics(v) for k,v in dict(G=y,C=c,AG=.75*norm(a)+.25*norm(y),AC=.75*norm(a)+.25*norm(c),AGC=.75*norm(a)+.125*(norm(y)+norm(c))).items()}
            print(arm,owner,row['ACC'],row[arm]['AGC'],flush=True)
            (out/f'cpu_result{owner}.json').write_text(json.dumps(row))
print('finished')
