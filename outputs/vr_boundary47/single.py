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
for owner in range(1,11):
    with np.load(out/f'private{owner}.npz') as d:
        ix,w,r=d['ix'],d['w'],d['r']
        assert (r[ix]<3).all() and len(set(ix))==len(ix)
        X=torch.tensor(d['x'][ix],device='cuda',dtype=torch.float32)/127.5-1
        A=torch.tensor(d['y'],device='cuda',dtype=torch.float32)/127.5-1
    limits=torch.quantile(X.flatten(),torch.tensor([.01,.99],device='cuda'))
    def scale(x):return (2*(x-limits[0])/(limits[1]-limits[0])-1).clamp(-1,1)
    X=scale(X)
    refa,refx=center(embed(A)),center(embed(X))
    groups=[np.flatnonzero(w[ix]==j) for j in range(40)]
    assert min(map(len,groups))>=2
    # Smooth spectral envelopes, three axes x eight frequency bands.
    def env(x):
        return x.reshape(len(x),3,8,10,80).mean((3,4))
    means=torch.stack([env(X[g]).mean(0) for g in groups])
    residual=env(X)-means[w[ix]]
    sd=residual.square().mean(0).sqrt().clamp_min(.015)
    def radius(v):
        return (v/sd).square().mean((1,2)).sqrt()
    limit=torch.quantile(radius(residual),.95)
    assert limit>0
    # Fixed real response center for the one-class control.
    centroid=response(A,X).mean(0).detach()
    for arm in ['N4','N5','N6','N7']:
        dst=out/f'{arm}_{owner}.pt'
        if dst.exists():continue
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        synth=np.random.default_rng(170)
        g=Forward2D().cuda()
        f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda()
        da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).cuda()
        dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).cuda()
        op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
        dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
        neg=nn.Sequential(nn.Linear(36,64),nn.SiLU(),nn.Linear(64,24),nn.Tanh()).cuda()
        nop=torch.optim.Adam(neg.parameters(),lr=.001)
        stats=[]
        for step in range(1,301):
            words=rng.choice(40,4,False)
            i,j=np.array([rng.choice(groups[k],2,False) for k in words]).T
            a,b=X[i],A[i]
            ab,ba=g(a),f(b)
            dop.zero_grad()
            ld=da(ab.detach()).mean()-da(b).mean()+dx(ba.detach()).mean()-dx(a).mean()
            for disc,real,fake in ((da,b,ab),(dx,a,ba)):
                ld=ld+10*compute_gradient_penalty(disc,real,fake,a.device)
            ld.backward();dop.step()
            op.zero_grad()
            rec=f(ab)
            loss=10*(F.l1_loss(ab,b)+.5*detail(ab,b)+F.l1_loss(ba,a)+F.l1_loss(rec,a)+F.l1_loss(g(ba),b))-da(ab).mean()-dx(ba).mean()
            # identical extra forward in all arms to match normalization updates
            alt=g(X[j]);altc=f(alt)
            h,h2=response(ab,rec),response(alt,altc)
            sim=(h*h2).sum(1)
            if arm=='N4':
                compact=((h-centroid)**2).sum(1)
                loss=loss+.5*compact.mean()
                stats.append(compact.detach().mean()[None])
            else:
                if arm=='N7':
                    loss=loss+.5*(1-sim).mean()
                z=torch.as_tensor(synth.normal(size=(4,12)),device=a.device,dtype=a.dtype)
                inp=torch.cat([(residual[i]/sd).flatten(1),z],1)
                def generate():
                    direction=neg(inp).view(4,3,8)
                    direction=F.avg_pool1d(direction,3,1,1,count_include_pad=False)*sd
                    if arm=='N5':
                        shift=direction*(.95*limit/radius(direction).clamp_min(.001))[:,None,None]
                    else:
                        shift=direction*(1.55*limit/radius(direction).clamp_min(.001))[:,None,None]-residual[i]
                    shift=F.interpolate(shift,80,mode='linear',align_corners=False)
                    fake=(a+shift.clamp(-.35,.35)[...,None]).clamp(-1,1)
                    rad=radius(env(fake)-means[words])/limit
                    return fake,rad,shift
                # Optimize the synthesizer only, then detach for the CycleGAN update.
                g.eval();f.eval()
                nop.zero_grad()
                fake,rad,shift=generate()
                ya=g(fake)
                score=(response(ya,f(ya))*h2.detach()).sum(1)
                penalty=.1*shift.square().mean()+.25*shift.diff(dim=2).square().mean()
                if arm!='N5':
                    penalty=penalty+.5*F.relu(1.1-rad).square().mean()
                grads=torch.autograd.grad(penalty-score.mean(),tuple(neg.parameters()))
                for par,grad in zip(neg.parameters(),grads):par.grad=grad
                nop.step()
                with torch.no_grad():
                    fake,rad,shift=generate()
                g.train();f.train()
                yn=g(fake)
                bad=(response(yn,f(yn))*h2).sum(1)
                ok=rad>1 if arm!='N5' else torch.ones_like(rad,dtype=torch.bool)
                hinge=F.relu(.1+bad-sim)
                loss=loss+(hinge*ok).sum()/ok.sum().clamp_min(1)
                stats.append(torch.stack([(rad>1).float().mean(),rad.mean(),bad.mean(),sim.mean(),(fake-a).abs().mean(),(hinge>0).float().mean()]).detach())
            loss.backward();op.step()
            if step%100==0:
                assert torch.isfinite(loss)
                print(owner,arm,step,float(loss),flush=True)
        print("audit",owner,arm,torch.stack(stats).mean(0).tolist(),flush=True)
        torch.save(dict(negative=neg.state_dict(),g=g.state_dict(),f=f.state_dict(),bounds=limits),dst.with_suffix('.tmp'))
        dst.with_suffix('.tmp').replace(dst)
print('complete')