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

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
import json
with np.load(D/'acc_eval_private.npz') as d:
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
    if personal:
        p=np.broadcast_to(np.stack([unit(z[fit&(u==i)].mean(0)) for i in ids]),p.shape)
    t=np.einsum('nd,nkd->nk',z,p[w])
    return np.stack([t[:,i]-np.delete(t,i,axis=1).max(1) for i in range(10)])
acc=score(raw)
def norm(s):return (s-s[bg].mean())/max(s[bg].std(),1e-8)
def metrics(s):
    cut=np.quantile(s[bg],.95,method='higher')
    fp,tp,_=roc_curve(who[q],s[q],drop_intermediate=False)
    return [int((s[q&~who]>cut).sum()),int((s[q&who]<=cut).sum()),round(float(np.interp(0,fp+tp-1,fp)),6)]
def dyn(z):
    b,g,c=z.T
    return np.c_[z,(g-c)*np.tanh(b),abs(g-c),abs(b-g),abs(b-c)]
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

from sklearn.linear_model import LogisticRegression
cal=(r>=3)&(r<5)
results={}
shape=T.mean(-1).flatten(1).cpu().numpy()
shape=unit(shape-shape.mean(1,keepdims=True))
for name,mat in [('S0',score(shape)),('S1',score(shape,True)),('ACC192',acc)]:
    for i,v in enumerate(mat):
        results.setdefault(f'U{i+1:02d}',{})[name]=stats(v,u==i+1,cal,q,True)

with torch.inference_mode():
    for arm in [k+str(s) for s in (42,43,44) for k in ('AE','NoNeg','NoGAN')]:
        zs=[]; errors=[]; audio=[]
        for owner in ids:
            who=u==owner
            bg=(r>=3)&(r<5)&~who
            assert bg.sum()==720
            a=acc[owner-1]

            dest=out/'relative23_private'/f'{arm}_{owner}.npz'
            if arm=='AE42':
                dest=out.parent/'vr_generated_template'/'relative23_private'/f'AE_{owner}.npz'
                assert dest.exists()
                bounds=torch.quantile(T[fit&who].flatten(),torch.tensor([.01,.99],device=device))
                raw_acc=(2*(T-bounds[0])/(bounds[1]-bounds[0])-1).clamp(-1,1)
                avg=raw_acc.mean(1,keepdim=True)
                ref=torch.stack([avg[fit&who&(w==j)].mean(0) for j in range(40)])
                dist=(avg-ref[W]).abs().mean((1,2,3)).cpu().numpy()
                def plain(vec):
                    h=embed(vec).cpu().numpy()
                    return score(unit(StandardScaler().fit(h[fit&who]).transform(h)))[owner-1]
                v=zscore(np.c_[a,plain(avg),plain(raw_acc)],bg)
                for label,scores in dict(MeanL1=-dist,MeanProto=v[:,1],MeanACC=.75*v[:,0]+.25*v[:,1],Identity=dual(v)).items():
                    results[f'U{owner:02d}'][label]=stats(scores,who,cal,q,True)
            if dest.exists():
                with np.load(dest) as cached:
                    zs.append(cached['z']);errors.append(cached['err']);audio.append(cached['audio'])
                continue
            path=(out.parent/'vr_persononly_s234' if arm=='S2' else out.parent/'vr_owner_boundary' if arm=='T3' else out)/f'{arm}_{owner}.pt'
            if arm=='T7':path=out.parent/'vr_dual_separate'/path.name
            while not path.exists():time.sleep(5)
            state=torch.load(path,map_location='cpu',weights_only=True)
            g=Forward2D().to(device)
            f=GeneratorAudioToAcc(1,64,3,upsample='resize').to(device)
            g.load_state_dict(state['g']);f.load_state_dict(state['f'])
            g.eval();f.eval()
            lo,hi=state['bounds'].tolist()
            pairs=[]; errs=[]; ae=[]
            enrol=fit&who
            assert (r[enrol]<3).all() and set(w[enrol])==set(range(40))
            reg=torch.cat([g((2*(b-lo)/(hi-lo)-1).clamp(-1,1)) for b in T[enrol].split(32)])
            template=torch.stack([reg[w[enrol]==k].mean(0) for k in range(40)])
            offset=0
            if device=="cpu":
                g.to(memory_format=torch.channels_last);f.to(memory_format=torch.channels_last)
            cache=out/'relative23_private'
            cache.mkdir(exist_ok=True)
            for idx,batch in enumerate(T.split(32 if device=='cuda' else 4)):
                if device=="cpu":batch=batch.contiguous(memory_format=torch.channels_last)
                if idx%100==0:print(arm,owner,idx,flush=True)
                y=g((2*(batch-lo)/(hi-lo)-1).clamp(-1,1))
                ae.append((y-template[W[offset:offset+len(y)]]).abs().mean((1,2,3)))
                offset+=len(y)
                cyc=f(y)
                pairs.append((embed(y),embed(cyc)))
                errs.append(((cyc+1)*.5*(hi-lo)+lo-batch).abs().mean((1,2,3)))
            def branch(z):
                z=torch.cat(z).cpu().numpy()
                return score(unit(StandardScaler().fit(z[fit&who]).transform(z)))[owner-1]
            audio.append(torch.cat(ae).cpu().numpy())
            errors.append(torch.cat(errs).cpu().numpy())
            y,c=map(branch,zip(*pairs))
            zs.append(zscore(np.c_[a,y,c],bg))
            np.savez(dest.with_suffix('.tmp.npz'),z=zs[-1],err=errors[-1],audio=audio[-1])
            dest.with_suffix('.tmp.npz').replace(dest)
            print(arm,owner,flush=True)
        losses=np.stack(errors)
        av=np.stack([zscore(v,cal&(u!=j+1)) for j,v in enumerate(audio)])
        cv=np.stack([zscore(v,cal&(u!=j+1)) for j,v in enumerate(errors)])
        for i,z in enumerate(zs):
            train=np.vstack([v[cal] for j,v in enumerate(zs) if i!=j])
            labels=np.concatenate([u[cal]==j+1 for j in range(10) if i!=j])
            pred=LogisticRegression(C=.1,class_weight='balanced',max_iter=500).fit(dyn(train),labels).decision_function(dyn(z))
            row=results.setdefault(f'U{i+1:02d}',{})
            mine=q&(u==i+1)
            pos=losses[i,mine,None]
            neg=np.stack([losses[i,q&(u!=i+1)&(w==j)] for j in w[mine]])
            swap=np.delete(losses[:,mine],i,axis=0).T
            def win(v):return float(((pos<v)+.5*(pos==v)).mean())
            row[arm+'_probe']=[float(pos.mean()),float(neg.mean()),win(neg),win(swap),float((pos[:,0]<swap.min(1)).mean())]
            # 80 genuine calibration scores; reject at most four unless ties
            cut=np.nextafter(np.sort(pred[cal&(u==i+1)])[4],-np.inf)
            rate=[float((pred[q&(u==j)]>cut).mean()) for j in ids if j!=i+1]
            row[arm+'_tail']=[float(np.mean(rate)),float((pred[mine]<=cut).mean()),max(rate)]
            bg=cal&(u!=i+1)
            rel=zscore(np.delete(losses,i,axis=0).min(0)-losses[i],bg)
            def compete(mat):return zscore(np.delete(mat,i,axis=0).min(0)-mat[i],bg)
            row[arm+'_real']=[]
            for v in (cv,av,cv+av):
                own=v[i,mine,None]
                others=np.stack([v[i,q&(u!=i+1)&(w==j)] for j in w[mine]])
                row[arm+'_real'].append(float(((own<others)+.5*(own==others)).mean()))
            row[arm+'_rank']=[float((v[i,mine]<np.delete(v,i,axis=0)[:,mine].min(0)).mean()) for v in [cv,av,cv+av]]
            for k,s in dict(single=-av[i],generated=zscore(dual(z),bg)+.1*compete(av),both=zscore(dual(z),bg)+.05*(compete(cv)+compete(av)),dual=dual(z),P1=pred,dualMin=zscore(dual(z),bg)+.1*rel,P1Min=zscore(pred,bg)+.1*rel).items():
                for bal in [True]:
                    row[f'{arm}_{k}_'+('bal' if bal else 'p95')]=stats(s,u==i+1,cal,q,bal)
        (out/'relative23.json').write_text(json.dumps(results))
print('finished')