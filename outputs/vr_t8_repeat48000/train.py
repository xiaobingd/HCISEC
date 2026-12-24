from pathlib import Path
import sys,time,torch,numpy as np
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint
def forward(module,x):
    if device!='cpu' or not torch.is_grad_enabled(): return module(x)
    return activation_checkpoint(module,x.requires_grad_(True),use_reentrant=True)

import os,hashlib
D=Path(os.environ["T8_SOURCE"])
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
torch.set_num_threads(1)
device='cuda' if torch.cuda.is_available() else 'cpu'
print('device',device,flush=True)
def distance(a,b):return (a-b).abs().flatten(1).mean(1)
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
def train(seed,wrong):
    global refa,refx
    model_id=('shift' if wrong else 'paired')+str(seed)
    print('run',model_id,flush=True)
    for owner in range(1,11):
        with np.load(out/'inputs48000'/f'private{owner}.npz') as d:
            ix,w,r=d['ix'],d['w'],d['r']
            assert (r[ix]<3).all() and len(set(ix))==len(ix)
            X=torch.tensor(d['x'][ix],device=device,dtype=torch.float32)/127.5-1
            A=torch.tensor(d['y'],device=device,dtype=torch.float32)/127.5-1
        limits=torch.quantile(X.flatten(),torch.tensor([.01,.99],device=device))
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
        for arm in ['T8']:
            audio=A[perm] if wrong else A
            refa=center(embed(audio))
            dst=out/f'{model_id}_{owner}.pt'
            if dst.exists():continue
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            synth=np.random.default_rng(170)
            g=Forward2D().to(device)
            f=GeneratorAudioToAcc(1,64,3,upsample='resize').to(device)
            da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).to(device)
            dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).to(device)
            op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
            dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
            checkpoint=dst.with_suffix('.resume')
            start=1
            networks=[g,f,da,dx,op,dop]
            if checkpoint.exists():
                saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
                for module,weights in zip(networks,saved['weights']):module.load_state_dict(weights)
                rng.bit_generator.state=saved['rng'];synth.bit_generator.state=saved['synth']
                torch.set_rng_state(saved['torch'])
                if device=='cuda' and saved['gpu'] is not None:torch.cuda.set_rng_state(saved['gpu'])
                start=saved['step']+1
                del saved
            begin=time.time()
            for step in range(start,301):
                words=rng.choice(40,4,False)
                i,j=np.array([rng.choice(groups[k],2,False) for k in words]).T
                op.zero_grad(set_to_none=True)
                a,b=X[i],audio[i]
                ab,ba=forward(g,a),forward(f,b)
                dop.zero_grad()
                ld=da(ab.detach()).mean()-da(b).mean()+dx(ba.detach()).mean()-dx(a).mean()
                for disc,real,fake in ((da,b,ab),(dx,a,ba)):
                    ld=ld+10*compute_gradient_penalty(disc,real,fake,a.device)
                ld.backward();dop.step();dop.zero_grad(set_to_none=True)
                da.requires_grad_(False);dx.requires_grad_(False)
                op.zero_grad()
                rec=forward(f,ab)
                loss=10*(F.l1_loss(ab,b)+.5*detail(ab,b)+F.l1_loss(ba,a)+F.l1_loss(rec,a)+F.l1_loss(forward(g,ba),b))-da(ab).mean()-dx(ba).mean()
                # identical extra forward in all arms to match normalization updates
                alt=forward(g,X[j]);altc=forward(f,alt)
                anchor=response(alt,altc)
                positive=response(ab,rec)
                sim=(positive*anchor).sum(1)
                loss=loss+.5*(1-sim).mean()+.2*F.relu(.025-positive.std(0)).mean()
                if arm!='T1':
                    # smooth axis-specific changes, scale from owner repeats
                    v=torch.tensor(synth.normal(size=(4,len(a),3,8)),device=a.device,dtype=a.dtype)
                    v=F.interpolate(v.flatten(0,1),size=80,mode='linear',align_corners=False).view(4,len(a),3,80)
                    v=v/v.square().mean((2,3),keepdim=True).sqrt().clamp_min(1e-6)
                    candidates=(a[None]+(2.5*v*scatter)[...,None]).clamp(-1,1)
                    neg=candidates[0]
                    if arm in ('T8','AE'):
                        g.eval();f.eval()
                        with torch.no_grad():
                            scores=[]
                            for candidate in candidates:
                                yy=g(candidate)
                                scores.append((response(yy,f(yy))*anchor.detach()).sum(1))
                            hard=torch.stack(scores).argmax(0)
                            neg=candidates[hard,torch.arange(len(a),device=a.device)]
                        g.train();f.train()
                    yy=forward(g,neg)
                    negcycle=forward(f,yy)
                    bad=(response(yy,negcycle)*anchor).sum(1)
                    loss=loss+F.relu(.12+bad-sim).mean()
                    # Same enrollment reference for clean and counterfactual inputs.
                    ref=audio[j]
                    pa,na=distance(ab,ref),distance(yy,ref)
                    pc,nc=distance(rec,a),distance(negcycle,neg)
                    ga=(na-pa)/pa.detach().mean().clamp_min(.05)
                    gc=(nc-pc)/pc.detach().mean().clamp_min(.05)
                    penalty=0.5*(F.relu(.10-ga)+F.relu(.10-gc)).mean()
                    dp=distance(ab,alt)
                    dn=distance(yy,alt)
                    # Require a ten percent gain over the detached within-word distance.
                    template_loss=(dp+F.relu(1.1*dp.detach()-dn)).mean()
                    loss=loss+min(1.,step/50)*(penalty+template_loss)
                assert torch.isfinite(loss)
                loss.backward();op.step()
                da.requires_grad_(True);dx.requires_grad_(True)
                if step==start or step%10==0 or step<=4:
                    print(owner,arm,step,'loss',round(loss.item(),4),'hinge',round(penalty.item(),4),'A_gap',round(ga.mean().item(),4),'C_gap',round(gc.mean().item(),4),'pos',round(dp.mean().item(),5),'neg',round(dn.mean().item(),5),'elapsed',round(time.time()-begin,1),flush=True)
                if step%25==0 or (device=='cpu' and step%5==0):
                    torch.save(dict(step=step,weights=[m.state_dict() for m in networks],rng=rng.bit_generator.state,synth=synth.bit_generator.state,torch=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if device=='cuda' else None),checkpoint.with_suffix('.saving'))
                    checkpoint.with_suffix('.saving').replace(checkpoint)
            torch.save(dict(g=g.state_dict(),f=f.state_dict(),bounds=limits,seed=seed,wrong=wrong,steps=300),dst.with_suffix('.tmp'))
            dst.with_suffix('.tmp').replace(dst)
            del networks,op,dop,g,f,da,dx

if __name__=='__main__':
    import fcntl,subprocess
    lock=open(out/'train.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('pid',os.getpid(),flush=True)
    for seed,wrong in [(43,False),(43,True),(44,False),(44,True),(42,True)]:
        train(seed,wrong)
        import gc,ctypes
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        if (out/'score.py').exists():
            subprocess.run([sys.executable,str(out/'score.py'),('shift' if wrong else 'paired')+str(seed)],check=True)
    print('complete',flush=True)
