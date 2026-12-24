from pathlib import Path
import torch,numpy as np,io,zipfile,sys
from torch import nn
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(4)
root=Path(sys.argv[1])
out=root/'work/vr_reverse48000'
pool=root/'work/vr_t8_repeat48000'
pack=zipfile.ZipFile(root/'checkpoints/vr_t8_cross48000/pack.zip')
D=dict(np.load(io.BytesIO(pack.read('base.npz'))))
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

import time
sys.path.insert(0,str(root/'work/legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAudioToAcc
def read(i):
    with np.load(pool/f'private{i}.npz') as d:
        return d['x'],d['w'],d['r'],np.full(len(d['w']),i)
x,w,r,u=map(np.concatenate,zip(*(read(i) for i in range(1,11))))
assert all(np.array_equal(v,D[k]) for v,k in zip([u,w,r],'uwr'))
begin=time.time()
device='cuda' if torch.cuda.is_available() else 'cpu'
def get(i):
    d=torch.load(root/f'checkpoints/vr_reverse48000/T8_{i}.pt',map_location='cpu',weights_only=True)
    g=Forward2D()
    f=GeneratorAudioToAcc(1,64,3,upsample='resize')
    g.load_state_dict(d['g']);f.load_state_dict(d['f'])
    return g.eval().to(device),f.eval().to(device),d['bounds'].tolist()
@torch.inference_mode()
def features(f,y):
    return torch.cat([f.model[:-10](b).mean((2,3)) for b in y.split(8)])
@torch.inference_mode()
def profile(res):
    return torch.nn.functional.avg_pool2d(res.abs(),(10,20)).flatten(1)
@torch.inference_mode()
def run():
    for i in range(1,11):
        g,f,(lo,hi)=get(i)
        for stage,mask in [('pilot',(r==3)&np.isin(w,[0,20])),('full',r>=3)]:
            if stage!=sys.argv[2]:continue
            path=out/f'{stage}{i}.npy'
            if path.exists():continue
            raw=torch.tensor(x[mask],dtype=torch.float32,device=device)/127.5-1
            y=torch.cat([g((2*(b-lo)/(hi-lo)-1).clamp(-1,1)) for b in raw.split(16)])
            if stage=='full':
                with np.load(pool/f'private{i}.npz') as d:
                    idx=d['ix']
                    assert np.all(d['r'][idx]<3)
                    a=torch.tensor(d['y'],device=device,dtype=torch.float32)/127.5-1
                    reg=torch.tensor(d['x'][idx],device=device,dtype=torch.float32)/127.5-1
                    wr=d['w'][idx]
                def residual(audio,target):
                    return profile(torch.cat([f(b) for b in audio.split(8)])*.5*(hi-lo)+.5*(hi+lo)-target)
                def norm(z):return torch.nn.functional.normalize(z,dim=1)
                def compare(enrol,query):
                    mean=enrol.mean(0)
                    refs=torch.stack([enrol[wr==k].mean(0) for k in range(40)])
                    return torch.stack([(norm(query-mean)*norm(refs[(w[mask]+s)%40]-mean)).sum(1) for s in (0,10,20,30)]).cpu().numpy()
                np.save(out/f'local{i}.npy',np.stack([compare(features(f,a),features(f,y)),compare(residual(a,reg),residual(y,raw))]))
            scores=[]
            for j in range(1,11):
                p=out/f'{stage}_{i}_{j}.npy'
                if not p.exists():
                    _,fj,(l,h)=get(j)
                    z=torch.cat([((fj(a)+1)*.5*(h-l)+l-b).abs().mean((1,2,3)) for a,b in zip(y.split(8),raw.split(8))])
                    np.save(p,z.cpu().numpy())
                scores.append(np.load(p))
            arr=np.stack(scores)
            assert np.max(abs(arr[i-1]+D['T8'][i-1,mask,3]))<1e-4
            np.save(path,arr)
            print(stage,i,round(time.time()-begin,1),flush=True)
run()
