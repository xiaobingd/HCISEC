"""Known-user K8 cross-prompt comparison. Run in the authorized cache directory."""
import copy,json,time,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import rankdata
torch.set_num_threads(1)
USERS=np.arange(1,11)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12)
class Student(nn.Module):
    def __init__(self,vocab_size=392,words=16):
        super().__init__()
        self.backbone=nn.Sequential(nn.Conv1d(147,64,5,padding=2),nn.GroupNorm(8,64),nn.GELU(),
          nn.Conv1d(64,64,3,padding=2,dilation=2),nn.GELU(),nn.Conv1d(64,64,3,padding=3,dilation=3),nn.GELU())
        self.phone_head=nn.Linear(64,vocab_size)
        self.attention=nn.Conv1d(64,1,1)
        self.identity=nn.Linear(128,192)
        self.classifier=nn.Linear(192,10,bias=False)
        self.word_head=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,words))

class IdentityEncoder(nn.Module):
 def __init__(self,words=12):
  super().__init__()
  # Keep the historical active-module initialization order, discard all auxiliary heads.
  source=Student(392,words);self.backbone=source.backbone;self.attention=source.attention;self.identity=source.identity;self.classifier=source.classifier
 def forward(self,x,valid):
  h=self.backbone(x);a=self.attention(h).squeeze(1).masked_fill(~valid,-1e4).softmax(1)*valid.float();a/=a.sum(1,keepdim=True).clamp_min(1e-12)
  mean=(h*a[:,None]).sum(2);std=(((h-mean[:,:,None]).square()*a[:,None]).sum(2)+1e-6).sqrt()
  return F.normalize(self.identity(torch.cat([mean,std],1)),dim=1)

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
        self.stem = nn.Sequential(nn.Conv1d(147,width,3,padding=1),nn.GELU())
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

def space(train,test,u,w):
    cells=[[train[(u==i)&(w==word)] for word in np.unique(w)] for i in USERS]
    means=np.array([[x.mean(0) for x in row] for row in cells])
    noise=(means-means.mean(1,keepdims=True)).reshape(-1,train.shape[1])
    _,s,axes=np.linalg.svd(noise,full_matrices=False)
    correction=(1/np.sqrt(1+s*s/((s*s).sum()/train.shape[1]))-1)[:,None]*axes
    def transform(x):
        return unit(x+(x@axes.T)@correction)
    anchor=unit(np.array([[transform(x).mean(0) for x in row] for row in cells]).mean(1))
    return test,transform(test),None,anchor

def finetune(g,f,x,y,seed):
    g,f=copy.deepcopy(g),copy.deepcopy(f)
    params=list(g.parameters())+list(f.parameters())
    opt=torch.optim.Adam(params,lr=2e-5,betas=(.5,.999))
    rng=np.random.default_rng(seed)
    for _ in range(25):
        j=rng.choice(len(x),min(4,len(x)),replace=False)
        a,b=x[j],y[j]
        ga,fb=g(a),f(b)
        paired=F.l1_loss(ga,b)+F.l1_loss(fb,a)
        cycle_loss=F.l1_loss(f(ga),a)+F.l1_loss(g(fb),b)
        opt.zero_grad()
        (10*paired+10*cycle_loss).backward()
        torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
        opt.step()
    return g,f


def dual_column(z,reg,anchor):
    means=z[reg].mean(1)
    directions=unit(means)
    partitions=np.array([[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]])
    quality=[directions[a]@directions[b]+directions[c]@directions[d]
             for (a,b),(c,d) in partitions]
    centers=means[partitions[np.argmax(quality)]].mean(1)
    prototypes=unit(unit(centers)+anchor)
    return (z@prototypes.T).max(1)

def conv(ci,co,stride=1,k=3):
    return nn.Sequential(nn.Conv2d(ci,co,k,stride,k//2),nn.InstanceNorm2d(co),nn.LeakyReLU(.2))


class Generator(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.encoder=nn.Sequential(conv(ci,12),conv(12,24,2),conv(24,32,2),conv(32,128,k=1))
        self.decoder=nn.Sequential(conv(128,32,k=1),nn.Upsample(scale_factor=2),conv(32,24),
                    nn.Upsample(scale_factor=2),conv(24,12),nn.Conv2d(12,co,3,padding=1),nn.Tanh())

    def forward(self,x):
        return self.decoder(self.encoder(x))

@torch.no_grad()
def embeddings(g,f,x,with_cycle):
    def pool(v):
        h=g.encoder(v)
        return torch.cat((h.mean((-2,-1)),h.std((-2,-1),unbiased=False)),1).numpy()
    batches=[]
    for v in x.split(32):
        batches.append((pool(v),pool(f(g(v)))) if with_cycle else (pool(v),))
    return [np.concatenate(items).astype(float) for items in zip(*batches)]

def independent_metrics(y,s,tau):
    y=np.asarray(y,dtype=bool);s=np.asarray(s);pos=int(y.sum());neg=len(y)-pos;assert pos and neg
    auc=(rankdata(s)[y].sum()-pos*(pos+1)/2)/(pos*neg)
    order=np.argsort(-s,kind='stable');sorted_s=s[order];ends=np.r_[np.flatnonzero(np.diff(sorted_s)!=0),len(y)-1]
    tp=np.r_[0,np.cumsum(y[order])[ends]];fp=np.r_[0,np.cumsum(~y[order])[ends]];x=fp/neg;f=1-tp/pos
    difference=x-f;k=np.flatnonzero(difference>=0)[0]
    if k==0:eer=float((x[0]+f[0])/2)
    else:
        a=-difference[k-1]/(difference[k]-difference[k-1]);eer=float(x[k-1]+a*(x[k]-x[k-1]))
    far=float(np.mean(s[~y]>=tau));frr=float(np.mean(s[y]<tau))
    return dict(EER=eer,AUC=float(auc),FAR=far,FRR=frr,TAR=1-frr,HTER=(far+frr)/2)

def identity_loss(pred, classifiers, users, words):
    z = F.normalize(pred, dim=1)
    ce = F.cross_entropy(16*z @ F.normalize(classifiers, dim=1).T, users-1)
    logits = z @ z.T / .1
    diagonal = torch.eye(len(z), dtype=torch.bool)
    same_user = users[:, None] == users
    positives = same_user & (words[:, None] != words)
    allowed = ~same_user | positives
    normalizer = torch.logsumexp(logits.masked_fill(~allowed | diagonal, -torch.inf), 1)
    assert positives.any(1).all()
    return ce + .1 * (normalizer - (logits*positives).sum(1)/positives.sum(1)).mean()

folds=[[0,10,7,13],[15,4,6,2],[5,14,1,11]]
dev=[16,17,33,34]
gal=[20,21,22,35]
U,W,O,V=[np.load(k+'.npy') for k in ('user','word','ordinal','valid')]
raw=np.load('acc.npy',mmap_mode='r')
ref=np.load('reference_embeddings_private.npz')
idx=ref['indices']
assert np.array_equal(idx,np.flatnonzero(np.isin(W,np.ravel(folds))))
u,w=U[idx],W[idx]
reg=np.array([[[np.flatnonzero((U==i)&(W==j)&(O==o))[0] for o in (0,1)] for j in gal] for i in USERS])
cal=np.flatnonzero(np.isin(W,[8,18,24,30,31]))
q=np.flatnonzero(np.isin(W,[25,26,27,28,29,12,19,32,37,38,39]))
trials=[('history',cal,q)]+[('dev',np.flatnonzero(np.isin(W,dev)&(W!=j)),np.flatnonzero(W==j)) for j in dev]
assert len(cal)==233 and len(q)==647 and sum(len(b) for _,_,b in trials[1:])==197
for _,a,b in trials:
    sets=[set(W[j].ravel()) for j in [idx,reg,a,b]]
    assert sum(map(len,sets))==len(set.union(*sets))
ev=np.unique(np.r_[reg.ravel(),cal,q,np.flatnonzero(np.isin(W,dev))])
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def build(seed,fold,arm,d,x,valid):
    torch.manual_seed(seed)
    m=ResidualPredictor(64,True)
    ck=Path(f'{arm}_{seed}_{fold}.pt')
    if arm=='A2':ck=Path(f'tdnn_s{seed}_f{fold}_private.pt')
    if arm=='A5':m.head[2]=nn.Linear(64,20)
    if ck.exists():
        m.load_state_dict(load(ck))
        return m.eval()
    assert arm!='A2'
    mask=d['mask'].astype(bool)
    y=d['target'].copy()
    if arm in ['A3','A4']:
        donor=d['P5_donor' if arm=='A3' else 'P4_donor'][mask]
        assert np.array_equal(np.sort(donor),np.flatnonzero(mask))
        assert (w[donor]==w[mask]).all() and ((u[donor]==u[mask])==(arm=='A3')).all()
        assert (donor!=np.flatnonzero(mask)).all()
        y[mask]=y[donor]
    target=torch.tensor(y)
    head=nn.Parameter(torch.randn(10,64))
    opt=torch.optim.AdamW([*m.parameters(),head],lr=.0003,weight_decay=.01)
    for step,j in enumerate(d['batches'],1):
        opt.zero_grad()
        if arm=='A1':
            last=m.head[2]
            m.head[2]=nn.Identity()
            z=m(x[j],valid[j])
            m.head[2]=last
            loss=identity_loss(z,head,torch.tensor(u[j]).long(),torch.tensor(w[j]).long())
        else:
            ok=mask[j]
            pred=m(x[j],valid[j])[ok]
            t=target[j][ok]
            if arm=='A5':
                loss=.5*F.huber_loss(pred[:,:4],t[:,:4])+.5*F.huber_loss(pred[:,4:],t[:,7:23])
            else:
                loss=.5*F.huber_loss(pred[:,:7],t[:,:7])+.5*F.huber_loss(pred[:,7:],t[:,7:])
        loss.backward()
        nn.utils.clip_grad_norm_([*m.parameters(),head],1,error_if_nonfinite=True)
        opt.step()
        if step in (10,100,300,500):print(time.time(),seed,fold,arm,step,float(loss),flush=True)
    torch.save(m.state_dict(),ck.with_suffix('.tmp'))
    ck.with_suffix('.tmp').replace(ck)
    return m.eval()
def encode(m,j,mean,std):
    with torch.no_grad():
        return np.concatenate([m(torch.tensor((raw[b]-mean)/std),torch.tensor(V[b])).numpy() for b in np.array_split(j,len(j)//32+1)])
def run(seed,fold,arm):
    dest=Path(f'{arm}_{seed}_{fold}.npy')
    if dest.exists():return
    held=np.isin(w,folds[fold])
    d=np.load(f't_{seed}_{fold}.npz')
    assert np.array_equal(d['indices'],idx) and not held[d['batches']].any() and not held[d['mask']].any()
    n=np.load(f'normalization_fold{fold}_private.npz')
    assert np.array_equal(n['fit_indices'],idx[~held])
    mean,std=n['mean'][None,:,None],n['std'][None,:,None]
    key=Path(f'ref{fold}.npy')
    if not key.exists():
        net=IdentityEncoder(8)
        state=load(f'reference_fold{fold}_private.pt')
        assert set(state['fit_words'])==set(w[~held])
        net.load_state_dict(state['model'])
        np.save(key,encode(net.eval(),ev,mean,std))
    ref1=ref['embeddings'][fold][held].astype(float)
    ref2=np.load(key).astype(float)
    if arm!='A0':
        if arm=='A6':
            h1,h2=np.load(f'h1_{seed}_{fold}.npy'),np.load(f'h2_{seed}_{fold}.npy')
        else:
            m=build(seed,fold,arm,d,torch.tensor((raw[idx]-mean)/std),torch.tensor(V[idx]))
            m.head[2]=nn.Identity()
            h1,h2=[unit(encode(m,j,mean,std)) for j in (idx[held],ev)]
            if arm=='A5':
                np.save(f'h1_{seed}_{fold}',h1)
                np.save(f'h2_{seed}_{fold}',h2)
    ii=np.searchsorted(ev,reg)
    def column(train,test,j):
        _,z,_,anchor=space(train,test,u[held],w[held])
        return dual_column(z,ii[j],anchor[j])
    if arm=='A6':
        data=np.load('fit_audio_spectra_private.npz')
        rega=np.load('registration_audio_seedset42_private.npz')
        assert np.array_equal(data['indices'],idx) and np.array_equal(rega['indices'],reg.ravel())
        legal=np.flatnonzero(~held&data['valid'])
        def resize(t):
            t=F.interpolate(torch.tensor(t),size=(40,32),mode='bilinear',align_corners=True)
            a=t[legal]
            return ((t-a.mean((0,2,3),keepdim=True))/(3*a.std((0,2,3),keepdim=True).clamp_min(1e-6))).clamp(-1,1)
        x=resize(raw[np.r_[idx,ev]].reshape(-1,3,49,146)[:,:,:,4:-4])
        y=resize(np.concatenate([data['audio'],rega['audio']]))
        g,f=Generator(3,1),Generator(1,3)
        state=load(f's{seed}_f{fold}_w10_n200_private.pt')
        g.load_state_dict(state['G']);f.load_state_dict(state['F'])
        shared=embeddings(g,f,x[:len(idx)][held],False)[0]
        loc,scale=shared.mean(0),shared.std(0).clip(1e-6)
        a=.5/np.sqrt(2)
        tr=unit(np.c_[ref1,a*unit((shared-loc)/scale),a*h1])
        cols=[]
        for j in range(10):
            good=np.flatnonzero(rega['valid'][8*j:8*j+8])+8*j
            assert len(good)>=4
            gg,_=finetune(g,f,x[len(idx)+ii.ravel()[good]],y[len(idx)+good],[seed,fold,j+1])
            personal=unit((embeddings(gg,f,x[len(idx):],False)[0]-loc)/scale)
            cols.append(column(tr,unit(np.c_[ref2,a*personal,a*h2]),j))
    else:
        if arm!='A0':ref1,ref2=unit(np.c_[ref1,.5*h1]),unit(np.c_[ref2,.5*h2])
        cols=[column(ref1,ref2,j) for j in range(10)]
    np.save(dest,np.column_stack(cols))
def report(seed,arm):
    s=np.mean([np.load(f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
    s=s-np.stack([np.delete(s,j,1).max(1) for j in range(10)],1)
    rows=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        for j in range(10):
            rows.append(dict(stage=stage,user=j+1,seed=seed,arm=arm,**independent_metrics(U[b]==j+1,s[np.searchsorted(ev,b),j],tau)))
    Path(f'{arm}_{seed}.json').write_text(json.dumps(rows))
    print(seed,arm,[round(100*np.mean([r[k] for r in rows[:10]]),4) for k in ('FAR','FRR','EER','HTER')],flush=True)
for seed in (42,43,44):
    for arm in ('A0','A2','A5','A6','A1','A3','A4'):
        for fold in range(3):run(seed,fold,arm)
        report(seed,arm)
