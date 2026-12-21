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
import time
chunks=[]
for i in range(1,11):
    with np.load(out/f'private{i}.npz') as d:
        chunks.append((d['x'],np.full(len(d['x']),i),d['w'],d['r']))
x,u,w,r=map(np.concatenate,zip(*chunks))
T=torch.tensor(x,dtype=torch.float32,device='cuda')/127.5-1
W=torch.tensor(w,device='cuda')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
import json
fit=r<3
q=r>=5
# Test only generated and cycled features. Same target templates rebuilt for every generator.
result={}
with torch.inference_mode():
    for arm in ['N5','N8','N9']:
        result[arm]={}
        for owner in range(1,11):
            path=out/f'{arm}_{owner}.pt'
            while not path.exists():time.sleep(5)
            state=torch.load(path,map_location='cpu',weights_only=True)
            g=Forward2D().cuda()
            f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda()
            g.load_state_dict(state['g']);f.load_state_dict(state['f'])
            g.eval();f.eval()
            lo,hi=state['bounds'].tolist()
            pairs=[]
            for batch in T.split(32):
                y=g((2*(batch-lo)/(hi-lo)-1).clamp(-1,1))
                pairs.append((embed(y),embed(f(y))))
            Y,C=[torch.cat(v) for v in zip(*pairs)]
            for target in range(1,11):
                ref=fit&(u==target)
                def branch(X):
                    z=project(X,center(X[ref]))
                    proto=F.normalize(torch.stack([z[ref&(w==k)].mean(0) for k in range(40)]),dim=1)
                    return (z*proto[W]).sum(1).cpu().numpy()
                score=.5*(branch(Y)+branch(C))
                # For each word, compare against all 27 same-word impostor probes.
                margins=[];wins=[];gen=[];imp=[]
                for k in range(40):
                    a=score[q&(u==target)&(w==k)]
                    b=score[q&(u!=target)&(w==k)]
                    assert len(a)==3 and len(b)==27
                    diff=a[:,None]-b
                    gen.append(a.mean());imp.append(b.mean())
                    margins.append(a.mean()-b.max())
                    wins.append(((diff>0)+.5*(diff==0)).mean())
                result[arm][f'U{target:02d}_M{owner:02d}']=[float(np.mean(t)) for t in (gen,imp,margins,wins)]
            print(arm,owner,flush=True)
        (out/'swap.json').write_text(json.dumps(result))
print("finished")
