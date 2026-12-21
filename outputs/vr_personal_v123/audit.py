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
from torch.nn import functional as F
from train_detail_full import DiscriminatorAudio,DiscriminatorAcc,compute_gradient_penalty,detail
torch.set_num_threads(2)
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json
parts=[]
for i in range(1,11):
    with np.load(out/f'private{i}.npz') as d:
        ix=d['ix']
        assert (d['r'][ix]<3).all()
        parts.append((d['x'][ix],d['y'],d['r'][ix],d['w'][ix],np.full(len(ix),i)))
x,a,r,w,u=map(np.concatenate,zip(*parts))
X=torch.tensor(x,device='cuda',dtype=torch.float32)/127.5-1
A=torch.tensor(a,device='cuda',dtype=torch.float32)/127.5-1
def features(z):return embed(z).cpu().numpy()
fit=r<2
test=r==2
v=features(X)
sc=StandardScaler().fit(v[fit])
lr=LogisticRegression(C=.01,max_iter=800).fit(sc.transform(v[fit]),u[fit])
def pred(z):return lr.predict(sc.transform(features(z)))
print('real',np.mean(pred(X[test])==u[test]),flush=True)
ans={}
low,high=torch.quantile(X[fit].flatten(),torch.tensor([.01,.99],device='cuda')).tolist()
with torch.no_grad():
    f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda().eval()
    for k in range(1,11):
        ck=torch.load(out/f'N8_{k}.pt',map_location='cpu',weights_only=True)
        f.load_state_dict(ck['f'])
        lo,hi=ck['bounds'].tolist()
        v=torch.cat([f(t) for t in A.split(32)])
        for i in range(1,11):
            # save only in target's own folder; no real outsider inputs needed for fine-tuning
            torch.save(v[u==i].clone().cpu(),out/f'v{i}_{k}.pt')
        for mode in ['native','common']:
            y=(v+1)*(hi-lo)/2+lo if mode=='native' else (v+1)*(high-low)/2+low
            pick=test&(u!=k)
            pr=pred(y[pick])
            ans[f'{mode}_{k}']=[len(pr),int((pr==k).sum()),int((pr==u[pick]).sum()),int((pred(y[test&(u==k)])==k).sum()),int((test&(u==k)).sum())]
        print(k,ans[f'native_{k}'],flush=True)
(out/'audit.json').write_text(json.dumps(ans))
