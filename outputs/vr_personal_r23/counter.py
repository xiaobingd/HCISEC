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
    raw=X
    X=scale(X)
    refa,refx=center(embed(A)),center(embed(X))
    groups=[np.flatnonzero(w[ix]==j) for j in range(40)]
    assert min(map(len,groups))>=2
    g=Forward2D().cuda().eval()
    f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda().eval()
    same=torch.tensor(w[ix,None]==w[ix][None,:],device='cuda',dtype=torch.float32)
    same.fill_diagonal_(0)
    assert same.sum(1).min()>0
    def load_model(k):
        state=torch.load(out/f'N8_{k}.pt',map_location='cpu',weights_only=True)
        g.load_state_dict(state['g']);f.load_state_dict(state['f'])
        lo,hi=state['bounds'].tolist()
        return (2*(raw-lo)/(hi-lo)-1).clamp(-1,1)
    @torch.no_grad()
    def templates(t):
        parts=[]
        for a in t.split(24):
            y=g(a);parts.append((embed(y),embed(f(y))))
        refs=[];scores=[]
        for seq in zip(*parts):
            v=torch.cat(seq);ref=center(v);z=project(v,ref)
            p=F.normalize(same@z,dim=1)
            refs.append((ref,p))
            scores.append((p*z).sum(1))
        return refs,sum(scores)/2
    best=torch.stack([templates(load_model(k))[1] for k in range(1,11) if k!=owner]).max(0).values
    @torch.no_grad()
    def synthesize():
        def reverse(k):
            load_model(k)
            return torch.cat([f(b) for b in A.split(16)])
        origin=reverse(owner)
        pool=[];teacher=[]
        for k in range(1,11):
            if k==owner:continue
            diff=reverse(k)-origin
            # Same perturbation energy before clipping, sign-reversed control.
            baseline=load_model(k)
            refs,_=templates(baseline)
            bounds=torch.load(out/f'N8_{k}.pt',map_location='cpu',weights_only=True)['bounds']
            lo,hi=bounds.tolist()
            pair=[];target=[]
            for sign in (1,-1):
                virtual=(X+sign*.5*diff).clamp(-1,1)
                pair.append(virtual)
                t=((virtual+1)*(limits[1]-limits[0])+2*(limits[0]-lo))/(hi-lo)-1
                yy=torch.cat([g(a) for a in t.clamp(-1,1).split(16)])
                cc=torch.cat([f(a) for a in yy.split(16)])
                target.append(sum((project(embed(v),ref)*p).sum(1) for v,(ref,p) in zip((yy,cc),refs))/2)
            pool.append(torch.stack(pair));teacher.append(torch.stack(target))
        return torch.stack(pool),torch.stack(teacher)
    pool,teacher=synthesize()
    for arm in ['R2','R3']:
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        assert torch.allclose(load_model(owner),X,atol=1e-5)
        op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=2e-5,betas=(.5,.999))
        donor=np.random.default_rng(123)
        gaps=[]
        for step in range(50):
            if step%10==0:
                refs,pre=templates(X)
                if not step:initial=(pre-best).mean().item()
            words=rng.choice(40,4,False)
            i,j=np.array([rng.choice(groups[k],2,False) for k in words]).T
            a,b=X[i],A[i]
            ab,ba=g(a),f(b)
            rec=f(ab)
            alt=g(X[j])
            repeat=1-(response(ab,rec)*response(alt,f(alt))).sum(1)
            loss=10*(F.l1_loss(ab,b)+.5*detail(ab,b)+F.l1_loss(ba,a)+F.l1_loss(rec,a)+F.l1_loss(g(ba),b))+.5*repeat.mean()
            score=sum((project(embed(v),ref)*p[i]).sum(1) for v,(ref,p) in zip((ab,rec),refs))/2
            loss=loss+2*F.relu(.03+best[i]-score).mean()
            k=donor.integers(0,9,4)
            side=int(arm=='R3')
            fake=pool[k,side,i]
            fy=g(fake)
            bad=sum((project(embed(v),ref)*p[i]).sum(1) for v,(ref,p) in zip((fy,f(fy)),refs))/2
            gap=teacher[k,side,i]-bad
            gaps.append(gap.detach().mean())
            loss=loss+2*F.relu(.03-gap).mean()
            op.zero_grad();loss.backward();op.step()
        assert torch.isfinite(loss)
        print(owner,arm,torch.stack(gaps).mean().item(),initial,(templates(X)[1]-best).mean().item(),flush=True)
        dst=out/f'{arm}_{owner}.pt'
        torch.save(dict(g=g.state_dict(),f=f.state_dict(),bounds=limits),dst.with_suffix('.tmp'))
        dst.with_suffix('.tmp').replace(dst)
print('finished')
