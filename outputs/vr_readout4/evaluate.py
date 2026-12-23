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
torch.set_num_threads(1)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=False
out=Path(__file__).resolve().parent
def embed(z):
    return torch.cat([z.mean(-1),z.std(-1),*(i.mean(-1) for i in z.chunk(4,-1))],1).flatten(1)
def center(z):
    return z.mean(0),z.std(0).clamp_min(.04)
def project(v,ref):
    return F.normalize((v-ref[0])/ref[1],dim=1)
def response(y,c):
    return torch.cat([project(embed(y),refa),project(embed(c),refx)],1)*.70710678
import time
chunks=[]
for i in range(1,11):
    with np.load(out/f'private{i}.npz') as d:
        chunks.append((d['x'],np.full(len(d['x']),i),d['w'],d['r']))
x,u,w,r=map(np.concatenate,zip(*chunks))
device="cuda" if torch.cuda.is_available() else "cpu"
T=torch.tensor(x,dtype=torch.float32,device=device)/127.5-1
W=torch.tensor(w,device=device)

from sklearn.metrics import roc_curve
import json
def stats(s,who,calmask,testmask,bal=False):
    neg=s[calmask&~who];pos=s[calmask&who]
    def criterion(t):
        a=(neg>t).mean();b=(pos<=t).mean()
        return max(a,b),a+b,a
    cut=min(np.unique(np.r_[-np.inf,neg,pos]),key=criterion) if bal else np.quantile(neg,.95,method='higher')
    fp,tp,_=roc_curve(who[testmask],s[testmask],drop_intermediate=False)
    return [int((s[testmask&~who]>cut).sum()),int((s[testmask&who]<=cut).sum()),round(float(np.interp(0,fp+tp-1,fp)),6)]
def zscore(v,m):
    return (v-v[m].mean(0))/np.maximum(v[m].std(0),1e-8)
def dual(z):
    return .75*z[:,0]+.125*(z[:,1]+z[:,2])


cal=(r>=3)&(r<5);q=r>=5;fit=r<3
assert len(set(zip(u,w,r)))==len(u)==3199 and q.sum()==1200 and cal.sum()==800
torch.manual_seed(42)
class Voice(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(80,96,5,padding=2),nn.BatchNorm1d(96),nn.SiLU(),nn.Conv1d(96,96,3,dilation=2,padding=2),nn.BatchNorm1d(96),nn.SiLU())
        self.fc=nn.Linear(192,64)
        self.cls=nn.Linear(64,10)
    def forward(self,a):
        y=self.body(a)
        return self.fc(torch.cat([y.mean(2),y.std(2)],1))
net=Voice().to(device)
R=[];L=[];words=[]
for i in range(10):
    with np.load(out/f'private{i+1}.npz') as d:
        idx=d['ix'];assert (d['r'][idx]<3).all() and len(idx)==len(d['y'])
        R.append(torch.tensor(d['y'][:,0],device=device,dtype=torch.float32)/127.5-1)
        L.extend([i]*len(idx));words.append(d['w'][idx])
A=torch.cat(R);L=torch.tensor(L,device=device)
assert len(A)==1199
op=torch.optim.AdamW(net.parameters(),lr=.002)
for step in range(300):
    k=torch.randint(len(A),(64,),device=device)
    loss=F.cross_entropy(net.cls(net(A[k])),L[k])
    op.zero_grad();loss.backward();op.step()
net.eval()
def features(a):
    mean=a.mean(-1)
    lt=F.normalize(mean-mean.mean(1,keepdim=True))
    env=F.avg_pool1d(a.transpose(1,2),5,1,2,count_include_pad=False).transpose(1,2)[:,:40]
    residual=F.normalize((a[:,:40]-env)[:,1:],dim=1)
    ac=torch.stack([(residual[:,k:]*residual[:,:-k]).sum(1) for k in range(2,6)],1)
    harm=F.normalize(torch.cat([ac.mean(2),ac.std(2)],1))
    shape=env.mean(2)
    shape=F.normalize(shape-shape.mean(1,keepdim=True))
    return dict(L1=a,LT=lt,Phys=torch.cat([shape,harm],1),Voice=F.normalize(net(a)))
def distances(a,ref,labels):
    result={}
    for name,v in features(a).items():
        p=ref[name][labels]
        result[name]=((v-p).abs().mean((1,2)) if name=='L1' else 1-F.cosine_similarity(v,p)).cpu().numpy()
    return result
results={}
with torch.inference_mode():
    for arm in ['T6','T7']:
        errors={};zs=[]
        for i in range(10):
            path=out.parent/('vr_dual_clean' if arm=='T6' else 'vr_dual_separate')/f'{arm}_{i+1}.pt'
            state=torch.load(path,map_location='cpu',weights_only=True)
            g=Forward2D().to(device)
            g.load_state_dict(state['g']);g.eval()
            lo,hi=state['bounds'].tolist()
            pred=torch.cat([g((2*(b-lo)/(hi-lo)-1).clamp(-1,1))[:,0] for b in T.split(32)])
            with np.load(out.parent/'vr_dual_separate/relative23_private'/f'{arm}_{i+1}.npz') as cache:
                zs.append(dual(cache['z']))
            for mode,a,labels in [('real',R[i],words[i]),('fake',pred[fit&(u==i+1)],w[fit&(u==i+1)])]:
                ref={k:torch.stack([v[labels==j].mean(0) for j in range(40)]) for k,v in features(a).items()}
                for k,v in distances(pred,ref,W).items():errors.setdefault(mode+k,[]).append(v)
            print(arm,i+1,flush=True)
        for i,b in enumerate(zs):
            who=u==i+1;bg=cal&~who;mine=q&who
            row=results.setdefault(f'U{i+1:02d}',{})
            row[arm+'base']=stats(b,who,cal,q,True)
            for k,arr in errors.items():
                mat=np.stack([zscore(v,cal&(u!=j+1)) for j,v in enumerate(arr)])
                own=mat[i,mine,None]
                other=np.stack([mat[i,q&~who&(w==j)] for j in w[mine]])
                rival=np.delete(mat,i,axis=0).min(0)
                rel=zscore(rival-mat[i],bg)
                row[arm+k]=stats(zscore(b,bg)+.1*rel,who,cal,q,True)+[float(((own<other)+.5*(own==other)).mean()),float((rel[mine]>rel[bg].mean()).mean()),float((mat[i,mine]<rival[mine]).mean()),stats(-mat[i],who,cal,q,True)[2]]
        (out/'summary.json').write_text(json.dumps(results))
print('finished')