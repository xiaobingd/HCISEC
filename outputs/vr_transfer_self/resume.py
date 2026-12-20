from pathlib import Path
import sys,time,torch,numpy as np
from torch import nn
D=Path('/root/vr_fullband_resume_42522')
sys.path.insert(0,str(D))
W=D/'work'
P=W/'vr_stop6'
sys.path.insert(0,str(W/'legacy_cyclegan_source_20261019'))
from model_drop import GeneratorAudioToAcc
torch.set_num_threads(1)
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
torch.set_num_threads(1)
from torch.nn import functional as F
from train_detail_full import DiscriminatorAudio,DiscriminatorAcc,compute_gradient_penalty,detail
torch.set_num_threads(1)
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
for owner in [int(sys.argv[1])]:
    with np.load(out/f'private{owner}.npz') as d:
        ix,w,r=d['ix'],d['w'],d['r']
        assert (r[ix]<3).all() and len(set(ix))==len(ix)
        X=torch.tensor(d['x'][ix],device='cpu',dtype=torch.float32)/127.5-1
        A=torch.tensor(d['y'],device='cpu',dtype=torch.float32)/127.5-1
    limits=torch.quantile(X.flatten(),torch.tensor([.01,.99],device='cpu'))
    def scale(x):return (2*(x-limits[0])/(limits[1]-limits[0])-1).clamp(-1,1)
    X=scale(X)
    with np.load(out/f'b{owner}.npz') as b:
        perturbed=scale(torch.tensor(b['fake'],device='cpu',dtype=torch.float32)/127.5-1)
        assert perturbed.shape==X.shape and (perturbed!=X).any()
    refa,refx=center(embed(A)),center(embed(X))
    groups=[np.flatnonzero(w[ix]==j) for j in range(40)]
    assert min(map(len,groups))>=2
    for arm in ['P4']:
        dst=out/f'{arm}_{owner}.pt'
        if dst.exists():continue
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        synth=np.random.default_rng(170)
        g=Forward2D().cpu()
        f=GeneratorAudioToAcc(1,64,3,upsample='resize').cpu()
        da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).cpu()
        dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).cpu()
        op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
        dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
        resume=out/'current_state.pt'
        nets=[g,f,da,dx,op,dop]
        first=1
        if resume.exists():
            ck=torch.load(resume,map_location='cpu',weights_only=False)
            if ck['owner']==owner:
                for net,state in zip(nets,ck['nets']):net.load_state_dict(state)
                torch.set_rng_state(ck['torch'])
                rng.bit_generator.state=ck['rng']
                first=ck['step']+1
            del ck
        start=time.time()
        for step in range(first,301):
            words=rng.choice(40,4,False)
            i,j=np.array([rng.choice(groups[k],2,False) for k in words]).T
            a,b=X[i],A[i]
            with torch.no_grad():ab,ba=g(a),f(b)
            dop.zero_grad()
            ld=da(ab.detach()).mean()-da(b).mean()+dx(ba.detach()).mean()-dx(a).mean()
            for disc,real,fake in ((da,b,ab),(dx,a,ba)):
                ld=ld+10*compute_gradient_penalty(disc,real,fake,a.device)
            ld.backward();dop.step()
            op.zero_grad()
            all_i,all_j=i,j
            for offset in [0,2]:
                i,j=all_i[offset:offset+2],all_j[offset:offset+2]
                a,b=X[i],A[i]
                ab,ba=g(a),f(b)
                rec=f(ab)
                loss=10*(F.l1_loss(ab,b)+.5*detail(ab,b)+F.l1_loss(ba,a)+F.l1_loss(rec,a)+F.l1_loss(g(ba),b))-da(ab).mean()-dx(ba).mean()
                # identical extra forward in all arms to match normalization updates
                alt=g(X[j]);altc=f(alt)
                if arm!='A1':
                    h,h2=response(ab,rec),response(alt,altc)
                    sim=(h*h2).sum(1)
                    loss=loss+.5*(1-sim).mean()
                    if arm=='P4':
                        fake=perturbed[i]
                        yn=g(fake)
                        hn=response(yn,f(yn))
                        loss=loss+F.relu(.1+(hn*h2).sum(1)-sim).mean()
                (loss/2).backward()
                del ab,ba,rec,alt,altc,yn,h,h2,hn,sim
            op.step()
            if step%10==0:
                torch.save(dict(owner=owner,step=step,torch=torch.get_rng_state(),rng=rng.bit_generator.state,nets=[v.state_dict() for v in nets]),resume.with_suffix('.tmp'))
                resume.with_suffix('.tmp').replace(resume)
            if step<=3 or step%10==0:
                print('seconds',time.time()-start,flush=True)
                assert torch.isfinite(loss)
                print(owner,arm,step,float(loss),flush=True)
        torch.save(dict(g=g.state_dict(),f=f.state_dict(),bounds=limits),dst.with_suffix('.tmp'))
        dst.with_suffix('.tmp').replace(dst)
print('complete')