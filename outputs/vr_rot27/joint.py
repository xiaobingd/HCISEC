from pathlib import Path
import sys, numpy as np, torch
from torch.nn import functional as F
base=Path('../vr_t8_repeat48000')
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



def data(K):
    parts=[]
    for i in range(1,11):
        d=np.load(base/'inputs48000'/f'private{i}.npz')
        lab=np.load(f'../vr_strict26/label{i}.npz')
        assert np.array_equal(lab['ix'],d['ix'])
        w,r=d['w'],d['r']
        ix=d['ix'] if K==3 else np.load(f'private{i}.npz')[f'i{K}']
        fit=np.isin(np.arange(len(r)),ix)
        assert (r[fit]<3).all() and fit.sum()==64 and not (w[fit]%5==4).any()
        Y=np.full((len(r),39),np.nan,np.float32)
        Y[d['ix']]=lab['Y']
        Y[~fit]=np.nan
        parts.append((d['x'],w,r,np.full(len(w),i),fit,Y))
    return map(np.concatenate,zip(*parts))
def run(K):
    x,w,r,u,fit,Y=data(K)
    X=torch.tensor(x.reshape(-1,240,80),device='cuda',dtype=torch.float32)/127.5-1
    mean=X[torch.tensor(fit,device='cuda')].mean((0,2),keepdim=True)
    sd=X[torch.tensor(fit,device='cuda')].std((0,2),keepdim=True).clamp_min(.01)
    X=(X-mean)/sd
    valid=np.isfinite(Y).all(1)&fit
    donor=np.arange(len(u))
    for word in range(40):
        for rep in range(3):
            ids=np.where(valid&(w==word)&(r==rep))[0]
            if len(ids)<2:valid[ids]=False
            else:donor[ids]=np.roll(ids,1)
    assert (u[donor[valid]]!=u[valid]).all()
    print('coverage',K,fit.sum(),valid.sum(),np.bincount(u[valid]),flush=True)
    target=torch.tensor(np.nan_to_num((Y-Y[valid].mean(0))/Y[valid].std(0).clip(.001)),device='cuda')
    for seed in (42,43,44):
        for arm in ('id','audio','wrong'):
            path=Path(f'k{K}/{arm}{seed}.npy')
            if path.exists():continue
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            m=ResidualPredictor(64,True).cuda()
            head=m.head[2]
            m.head[2]=nn.Identity()
            cls=nn.Linear(64,10).cuda()
            opt=torch.optim.AdamW([*m.parameters(),*cls.parameters(),*head.parameters()],lr=.001)
            for step in range(500):
                j=rng.choice(np.where(fit)[0],40,False)
                z=m(X[j],torch.ones(len(j),80,device='cuda'))
                loss=F.cross_entropy(cls(z),torch.tensor(u[j]-1,device='cuda'))
                ok=valid[j]
                if arm!='id' and ok.any():
                    pred=head(z[ok])
                    t=target[donor[j[ok]] if arm=='wrong' else j[ok]]
                    loss=loss+.5*(F.huber_loss(pred[:,:7],t[:,:7])+F.huber_loss(pred[:,7:],t[:,7:]))
                opt.zero_grad()
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                h=torch.cat([m(a,torch.ones(len(a),80,device='cuda')) for a in X.split(64)])
                assert torch.isfinite(h).all()
                np.save(path,h.cpu().numpy())
            print(K,seed,arm,flush=True)
if __name__=='__main__':
    Path('k3').mkdir(exist_ok=True)
    run(2)
