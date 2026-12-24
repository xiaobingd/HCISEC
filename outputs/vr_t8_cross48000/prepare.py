from pathlib import Path
import torch,numpy as np,io,zipfile,sys
from torch import nn
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(4)
root=Path(sys.argv[1])
out=root/'work/vr_t8_cross48000'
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
def embed(z):
    return torch.cat([z.mean(-1),z.std(-1),*(i.mean(-1) for i in z.chunk(4,-1))],1).flatten(1)
chunks=[]
for i in range(1,11):
    with np.load(pool/f'private{i}.npz') as d:
        chunks.append((d['x'],np.full(len(d['x']),i),d['w'],d['r']))
x,u,w,r=map(np.concatenate,zip(*chunks))

assert all(np.array_equal(v,D[k]) for v,k in zip([u,w,r],'uwr'))
T=torch.tensor(x,dtype=torch.float32)/127.5-1
W=torch.tensor(w)
with np.load(root/'work/vr_temporal600_auth_ten/acc_eval_private.npz') as d:
    index={tuple(key):i for i,key in enumerate(zip(d['u'],d['w'],d['r']))}
    assert len(index)==len(x)==3199
    raw=d['acc192'][[index[key] for key in zip(u,w,r)]]
fit=r<3
q=r>=5
ids=range(1,11)
first=np.array([[np.flatnonzero(fit&(u==i)&(w==j))[np.argmin(r[fit&(u==i)&(w==j)])] for j in range(40)] for i in ids])
def unit(z):return z/np.maximum(1e-12,np.linalg.norm(z,axis=-1,keepdims=True))
def score(z,personal=False):
    cells=z[first]
    a=(cells-cells.mean(1,keepdims=True)).reshape(400,-1)
    _,s,v=np.linalg.svd(a,full_matrices=False)
    z=unit(z+(z@v.T)@((1/np.sqrt(1+s*s/(s@s/z.shape[1]))-1)[:,None]*v))
    p=np.array([unit(np.stack([z[fit&(w==j)&(u==i)].mean(0) for i in ids])) for j in range(40)])

    return [np.stack([t[:,i]-np.delete(t,i,axis=1).max(1) for i in range(10)]) for j in shifts for t in [np.einsum('nd,nkd->nk',z,p[(w+j)%40])]]
shifts=[0,10,20,30]
acc=score(raw)
def dist(vec,mask):
    ref=torch.stack([vec[mask&(w==j)].mean(0) for j in range(40)])
    return [-torch.cat([(vec[k:k+64]-ref[(W[k:k+64]+j)%40]).abs().mean((1,2,3)) for k in range(0,len(w),64)]).numpy() for j in shifts]
rows=[[] for _ in shifts]
with torch.inference_mode():
    for i in ids:
        g=Forward2D().eval()
        weights,bounds=torch.load(io.BytesIO(pack.read(f'g{i}.pt')),map_location='cpu',weights_only=True)
        g.load_state_dict(weights)
        mask=fit&(u==i)
        lo,hi=bounds
        x0=(2*(T-lo)/(hi-lo)-1).clamp(-1,1)
        def branch(vec):
            h=embed(vec).numpy()
            return score(unit(StandardScaler().fit(h[mask]).transform(h))),dist(vec,mask)
        l,d1=branch(x0.mean(1,keepdim=True))
        h,d2=branch(x0)
        fake=torch.cat([g(b) for b in x0.split(16)])
        da=dist(fake,mask)
        for k in range(4):
            rows[k].append(np.c_[acc[k][i-1],l[k][i-1],h[k][i-1],d1[k],d2[k],da[k],D['T8'][i-1,:,3]])
        delta=np.abs(rows[0][-1]-np.c_[D['ACC'][i-1],D['T8'][i-1,:,2:]]).max(0)
        print(i,delta,flush=True)
        np.save(out/f'row{i}.npy',np.stack([v[-1] for v in rows]))
