import torch,sys,numpy as np,base64,io,zipfile
from torch import nn
from pathlib import Path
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

root=Path(sys.argv[1])
out=root/'work/vr_audio_error'
zipdata=zipfile.ZipFile(io.BytesIO(base64.b64decode((out/'transfer.b64').read_bytes())))
data=[np.load(root/f'work/vr_persononly/private{i}.npz') for i in range(1,11)]
audio=[np.load(out/f'private{i}.npz') for i in range(1,11)]
u=np.concatenate([np.full(len(d['r']),i) for i,d in enumerate(data)])
r=np.concatenate([d['r'] for d in data])
w=np.concatenate([d['w'] for d in data])
sel=r>=3
X=torch.tensor(np.concatenate([d['x'] for d in data])[sel],dtype=torch.float32)/127.5-1
Y=np.concatenate([d['y'] for d in audio])[sel]
np.savez(out/'keys.npz',u=u[sel],w=w[sel],r=r[sel])
for name in zipdata.namelist():
    if name.endswith('.npz'):(out/Path(name).name).write_bytes(zipdata.read(name))
keys=list(zip(u[sel],w[sel],r[sel]))
index={k:j for j,k in enumerate(keys)}
wrong=Y[[index[h,j,(3+(k-3+1)%2 if k<5 else 5+(k-5+1)%3)] for h,j,k in keys]]
with torch.inference_mode():
    for i in range(10):
        path=root/f'checkpoints/vr_audio_error/g{i+1}.pt'
        path.write_bytes(zipdata.read(path.name))
        state,(lo,hi)=torch.load(path,map_location='cpu',weights_only=True)
        g=Forward2D().eval().to(memory_format=torch.channels_last)
        g.load_state_dict(state)
        a=audio[i]
        target=np.stack([a['y'][(data[i]['w']==j)&(data[i]['r']<3)].mean(0) for j in range(40)])
        fake=torch.cat([g(((b-lo)*2/(hi-lo)-1).clamp(-1,1).contiguous(memory_format=torch.channels_last)) for b in X.split(12)]).numpy()
        fake=(fake+1)*.5*(a['hi']-a['lo'])+a['lo']
        err=lambda y:np.abs(fake-y).mean((1,2,3))
        np.savez(out/f'error{i+1}.npz',real=err(Y),wrong=err(wrong),static=np.abs(target[w[sel]]-Y).mean((1,2,3)),template=err(target[w[sel]]))
        print(i+1,flush=True)