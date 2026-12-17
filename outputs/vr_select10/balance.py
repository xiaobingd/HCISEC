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
def test_model(final=False):
    g.eval();f.eval()
    mask=np.ones(len(u),bool) if final else (r<5)&known
    with torch.no_grad():
        chunks=[]
        for v in T[mask].split(32):
            y=g(v)
            chunks.append(torch.cat([embed(y),embed(f(y))],1))
        z=torch.cat(chunks).cpu().numpy()
    tr=(fit&known)[mask]
    z=StandardScaler().fit(z[tr]).transform(z)
    lr=LogisticRegression(C=.1,class_weight='balanced',max_iter=300).fit(z[tr],who[mask][tr])
    scores=np.zeros(len(u));scores[mask]=lr.decision_function(z)
    cut=np.quantile(scores[(r==3)&known&~who],.95,method='higher')
    assert final
    def metrics(c):
        gp=scores[q&who]
        ip=scores[q&~known]
        ap=scores[q&~who]
        return [int((ip>c).sum()),int((gp<=c).sum()),int((ap>c).sum())]
    cp=scores[(r==3)&who]
    cn=scores[(r==3)&known&~who]
    def criterion(c):
        far=(cn>c).mean()
        frr=(cp<=c).mean()
        return max(far,frr),far+frr,far
    balanced=min(np.unique(np.r_[cp,cn,-np.inf]),key=criterion)
    return dict(original=metrics(cut),balanced=metrics(balanced))

outcomes=[]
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
    counts=test_model(True)
    assert counts['original']==[row['query'][k] for k in ['fa','fr','allfa']]
    outcomes.append([label,row['n'],row['chosen'],counts['original'],counts['balanced'],[[v['fa'],v['fr']] for v in row['dev'].values()]])
    print(label,counts,flush=True)
    (out/'results.json').write_text(json.dumps(outcomes,separators=(',',':')))
