from pathlib import Path
import sys,time,torch,numpy as np
from torch import nn
D=Path('D:/Codex/HCISEC')
W=D/'work'
P=W/'vr_local2d_full6'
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
data=np.load(W/'vr_temporal600_auth_ten/acc_eval_private.npz')
X=torch.from_numpy(data['spectrogram']).contiguous(memory_format=torch.channels_last)

for i in range(1,7):
    out=P/f'view{i}.pt'
    if out.exists():continue
    path=D/f'checkpoints/vr_feature_probe/spatial_detail_u{i}.pt'
    for _ in range(120):
        if path.exists() and path.stat().st_size>30000000:break
        time.sleep(3)
    ck=read(path)
    g=Forward2D().eval()
    f=GeneratorAudioToAcc(1,64,3).eval()
    for net,key in [(g,'G'),(f,'F')]:
        net.load_state_dict(ck[key])
        net.to(memory_format=torch.channels_last)
    z=[]
    with torch.inference_mode():
        for b in X.split(16):
            y=g(b)
            z.append(torch.cat([y,f(y)],1).half())
    torch.save(torch.cat(z),out.with_suffix('.tmp'))
    out.with_suffix('.tmp').replace(out)
    print(i,time.ctime(),flush=True)



