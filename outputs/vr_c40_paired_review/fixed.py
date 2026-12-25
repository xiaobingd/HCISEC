import numpy as np,torch,json
from torch import nn
from sklearn.metrics import roc_curve
torch.set_num_threads(1)
class TemporalBlock(nn.Module):
    def __init__(self, width, dilation, multiscale):
        super().__init__()
        self.multiscale = multiscale
        if multiscale:
            self.convs = nn.ModuleList(nn.Conv1d(width//4, width//4, 3, padding=dilation,
                                                 dilation=dilation) for _ in range(3))
            self.mix = nn.Conv1d(width, width, 1)
            self.squeeze = nn.Sequential(nn.Conv1d(width,16,1), nn.GELU(),
                                         nn.Conv1d(16,width,1), nn.Sigmoid())
        else:
            self.conv = nn.Conv1d(width,width,3,padding=dilation,dilation=dilation)
        self.activation = nn.GELU()

    def forward(self, x, weight):
        if self.multiscale:
            chunks = x.chunk(4, dim=1)
            outputs = [chunks[0]]
            for index, conv in enumerate(self.convs, 1):
                outputs.append(self.activation(conv(chunks[index]+outputs[-1])))
            update = self.mix(torch.cat(outputs, dim=1))
            update = update * self.squeeze((update*weight).sum(2,keepdim=True))
        else:
            update = self.conv(x)
        return self.activation(x+update)


class ResidualPredictor(nn.Module):
    def __init__(self, width, multiscale, attentive=False, downsample=False):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(240,width,3,padding=1),nn.GELU())
        self.blocks = nn.ModuleList(TemporalBlock(width,d,multiscale) for d in (1,2,4))
        self.merge = nn.Conv1d(3*width,64,1)
        self.head = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,39))
        self.downsample = downsample
        with torch.random.fork_rng(devices=[]):
            self.pool = AttentiveStatistics() if attentive else None

    def forward(self, x, valid):
        mask = valid[:,None]
        weight = mask / mask.sum(2,keepdim=True).clamp_min(1)
        h = self.stem(x * mask)
        levels = []
        for index, block in enumerate(self.blocks):
            if self.downsample and index == 1:
                # Group adjacent frames using the valid-frame count as the denominator.
                count = nn.functional.avg_pool1d(mask.float(),2,ceil_mode=True)
                h = nn.functional.avg_pool1d(h*mask,2,ceil_mode=True)/count.clamp_min(.5)
                mask = count > 0
                weight = mask / mask.sum(2,keepdim=True).clamp_min(1)
            h = block(h * mask, weight)
            levels.append(h.repeat_interleave(2,dim=2)[:,:,:x.shape[2]]
                          if self.downsample and index else h)
        y = self.merge(torch.cat(levels,dim=1))
        if self.pool is not None:
            return self.head(self.pool(y,valid))
        weight = valid[:,None] / valid.sum(1,keepdim=True)[:,None].clamp_min(1)
        mean = (y*weight).sum(2)
        std = ((y-mean[:,:,None]).square().mul(weight).sum(2)+1e-6).sqrt()
        return self.head(torch.cat((mean,std),dim=1))


rows=[]
for i in range(1,11):
    d=np.load(f'private{i}.npz')
    ix=d['ix']
    assert np.array_equal(np.sort(ix),np.where(d['r']<3)[0])
    rows.append((d['x'],d['y'][ix.argsort()],d['r'],d['w'],np.full(len(d['r']),i-1)))
x,y,r,w,u=map(np.concatenate,zip(*rows))
assert len(set(zip(u,w,r)))==3199
fit=r<3
cal=(r>=3)&(r<5)
q=r>=5
assert [fit.sum(),cal.sum(),q.sum()]==[1199,800,1200]
def norm(z):
    return z/np.maximum(1e-8,np.linalg.norm(z,axis=-1,keepdims=True))
def scale(s):
    b=s[cal[:,None] & (u[:,None]!=np.arange(10))].reshape(-1)
    return (s-b.mean())/b.std()
def evaluate(s):
    results=[]
    for i in range(10):
        cut=np.quantile(s[cal&(u!=i),i],.95,method='higher')
        far=(s[q&(u!=i),i]>cut).mean()
        frr=(s[q&(u==i),i]<=cut).mean()
        f,t,_=roc_curve(u[q]==i,s[q,i],drop_intermediate=False)
        results.append([far,frr,(far+frr)/2,np.interp(0,f+t-1,f)])
    return np.array(results)*100
z=np.stack([np.load(f'relative23_private/T6_{i}.npz')['z'] for i in range(1,11)],1)
assert z.shape==(3199,10,3) and np.isfinite(z).all()
a=scale(z[:,:,0])
g=scale(z[:,:,1:].mean(2))
out=[evaluate(a),evaluate(a+.5*g)]
print('C01',np.mean(out,axis=1),flush=True)
X=torch.tensor(x.reshape(-1,240,80),dtype=torch.float32)/127.5-1
Y=torch.tensor(y[:,0],dtype=torch.float32)
Y=nn.functional.adaptive_avg_pool1d(Y.transpose(1,2),13).transpose(1,2)
Y=torch.cat([Y.mean(2),Y.std(2),Y.diff(dim=2).abs().mean(2)],1)
Y=(Y-Y.mean(0))/Y.std(0).clamp_min(.01)
S=[]
for seed in [42,43,44]:
    torch.manual_seed(seed)
    net=ResidualPredictor(64,True)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    A=X[fit]
    for _ in range(500):
        j=torch.randint(len(A),(24,))
        loss=nn.functional.smooth_l1_loss(net(A[j],torch.ones(24,80)),Y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    net.head[2]=nn.Identity()
    with torch.no_grad():
        h=torch.cat([net(b,torch.ones(len(b),80)) for b in X.split(64)]).numpy()
    h=norm((h-h[fit].mean(0))/h[fit].std(0).clip(.0001))
    p=norm(np.array([[h[fit&(u==i)&(w==k)].mean(0) for i in range(10)] for k in range(40)]))
    b=np.einsum('nd,nud->nu',h,p[w])
    S.append(scale(np.stack([b[:,i]-np.delete(b,i,axis=1).max(1) for i in range(10)],1)))
    print(seed,flush=True)
b=np.mean(S,0)
# Primary comparison: TDNN weight fixed at .5. Secondary: .25.
for t in (0.,.25,.5):
    ref=a+t*b
    for weight in (0.,.25,.5):
        test=ref+weight*g
        for i,row in enumerate(evaluate(test)):
            owner=u==i
            neg=cal&~owner
            c0=np.quantile(ref[neg,i],.95,method='higher')
            c1=np.quantile(test[neg,i],.95,method='higher')
            old=ref[:,i]>c0
            new=test[:,i]>c1
            changes=[int((q&mask&event).sum()) for mask in (owner,~owner)
                     for event in ((~old)&new,old&(~new))]
            print('FIX',t,weight,i+1,*np.round(row,5),*changes)
