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
    perm=np.arange(len(ix))
    for group in groups:perm[group]=np.roll(group,1)
    assert (r[ix][perm]!=r[ix]).all() and (w[ix][perm]==w[ix]).all()
    assert len(ix)==len(A)
    scatter=torch.stack([X[h].mean(-1).std(0) for h in groups]).median(0).values.clamp(.015,.12)
    for arm,seed in [('T5',42),('T3',43),('T5',43)]:
        audio=A
        dst=out/f'{arm}s{seed}_{owner}.pt'
        if dst.exists():continue
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        synth=np.random.default_rng(170)
        g=Forward2D().cuda()
        f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda()
        da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).cuda()
        dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).cuda()
        op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
        dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
        for step in range(1,301):
            words=rng.choice(40,4,False)
            i,j=np.array([rng.choice(groups[k],2,False) for k in words]).T
            a,b=X[i],audio[i]
            ab,ba=g(a),f(b)
            dop.zero_grad()
            ld=da(ab.detach()).mean()-da(b).mean()+dx(ba.detach()).mean()-dx(a).mean()
            for disc,real,fake in ((da,b,ab),(dx,a,ba)):
                ld=ld+10*compute_gradient_penalty(disc,real,fake,a.device)
            ld.backward();dop.step()
            op.zero_grad()
            rec=f(ab+.015*torch.randn_like(ab) if arm=='T4' else ab)
            loss=10*(F.l1_loss(ab,b)+.5*detail(ab,b)+F.l1_loss(ba,a)+F.l1_loss(rec,a)+F.l1_loss(g(ba),b))-da(ab).mean()-dx(ba).mean()
            # identical extra forward in all arms to match normalization updates
            alt=g(X[j]);altc=f(alt)
            anchor=response(alt,altc)
            positive=response(ab,rec)
            sim=(positive*anchor).sum(1)
            loss=loss+.5*(1-sim).mean()+.2*F.relu(.025-positive.std(0)).mean()
            if arm!='T1':
                # smooth axis-specific changes, scale from owner repeats
                synth2=synth.normal(size=(4,len(a),3,8))
                v=torch.tensor(synth2,device=a.device,dtype=a.dtype)
                v=F.interpolate(v.flatten(0,1),size=80,mode='linear',align_corners=False).view(4,len(a),3,80)
                v=v/v.square().mean((2,3),keepdim=True).sqrt().clamp_min(1e-6)
                candidates=(a[None]+(2.5*v*scatter)[...,None]).clamp(-1,1)
                neg=candidates[0]
                if arm in ('T3','T5'):
                    g.eval();f.eval()
                    with torch.no_grad():
                        yy=g(candidates.flatten(0,1))
                        hard=(response(yy,f(yy)).view(4,len(a),-1)*anchor.detach()).sum(2).argmax(0)
                        neg=candidates[hard,torch.arange(len(a),device=a.device)]
                    if arm=='T5':
                        # ascend in the 8-knot space; project to the same standardized RMS
                        knots=torch.tensor(synth2,device=a.device,dtype=a.dtype)[hard,torch.arange(len(a),device=a.device)]
                        def candidate(k):
                            smooth=F.interpolate(k,size=80,mode='linear',align_corners=False)
                            smooth=smooth/smooth.square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-6)
                            return (a+(2.5*smooth*scatter)[...,None]).clamp(-1,1)
                        k=knots.requires_grad_()
                        yhat=g(candidate(k))
                        objective=(response(yhat,f(yhat))*anchor.detach()).sum()
                        grad,=torch.autograd.grad(objective,k)
                        with torch.no_grad():
                            updated=candidate(k+.25*grad/grad.square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-8))
                            yy=g(updated)
                            gain=(response(yy,f(yy))*anchor.detach()).sum(1)-(response(yhat.detach(),f(yhat.detach()))*anchor.detach()).sum(1)
                            neg=torch.where((gain>0)[:,None,None,None],updated,neg)
                    g.train();f.train()
                yy=g(neg)
                bad=(response(yy,f(yy))*anchor).sum(1)
                loss=loss+F.relu(.12+bad-sim).mean()
            loss.backward();op.step()
            if step%100==0:
                assert torch.isfinite(loss)
                print(owner,arm,step,float(loss),flush=True)
        torch.save(dict(g=g.state_dict(),f=f.state_dict(),bounds=limits),dst.with_suffix('.tmp'))
        dst.with_suffix('.tmp').replace(dst)
print('complete')