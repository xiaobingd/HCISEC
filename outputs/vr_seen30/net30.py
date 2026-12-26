from joint import *
from scipy.stats import rankdata
USERS=np.arange(1,11)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12)
class Student(nn.Module):
    def __init__(self,vocab_size=392,words=16):
        super().__init__()
        self.backbone=nn.Sequential(nn.Conv1d(240,64,5,padding=2),nn.GroupNorm(8,64),nn.GELU(),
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


def dual_column(z,reg,anchor):
    means=z[reg].mean(1)
    directions=unit(means)
    partitions=np.array([[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]])
    quality=[directions[a]@directions[b]+directions[c]@directions[d]
             for (a,b),(c,d) in partitions]
    centers=means[partitions[np.argmax(quality)]].mean(1)
    prototypes=unit(unit(centers)+anchor)
    return (z@prototypes.T).max(1)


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
    diagonal = torch.eye(len(z), dtype=torch.bool,device=z.device)
    same_user = users[:, None] == users
    positives = same_user & (words[:, None] != words)
    allowed = ~same_user | positives
    normalizer = torch.logsumexp(logits.masked_fill(~allowed | diagonal, -torch.inf), 1)
    assert positives.any(1).all()
    return ce + .1 * (normalizer - (logits*positives).sum(1)/positives.sum(1)).mean()


out=Path('seen30')
out.mkdir(exist_ok=True)
parts=[]
for i in USERS:
    d=np.load(base/'inputs48000'/f'private{i}.npz')
    lab=np.load(f'../vr_strict26/label{i}.npz')
    assert np.array_equal(lab['ix'],d['ix'])
    y=np.full((len(d['r']),39),np.nan,np.float32)
    y[d['ix']]=lab['Y']
    parts.append((d['x'],d['w'],d['r'],np.full(len(y),i),y))
x,w,r,u,Y=map(np.concatenate,zip(*parts))
fit=r<3
assert fit.sum()==1199
def train(seed,f):
    tr=fit
    X=torch.tensor(x.reshape(-1,240,80),device='cuda',dtype=torch.float32)/127.5-1
    xt=X[tr]
    X=(X-xt.mean((0,2),keepdim=True))/xt.std((0,2),keepdim=True).clamp_min(.01)
    valid=tr&np.isfinite(Y).all(1)
    donor=np.arange(len(x))
    for word in np.unique(w[tr]):
        for rep in range(3):
            j=np.where(valid&(w==word)&(r==rep))[0]
            if len(j)<2:valid[j]=False
            else:donor[j]=np.roll(j,1)
    assert np.all(u[valid]!=u[donor[valid]]) and tr[donor[valid]].all()
    y=torch.tensor(np.nan_to_num((Y-Y[valid].mean(0))/Y[valid].std(0).clip(.001)),device='cuda')
    ids=torch.tensor(u,device='cuda').long()
    words=torch.tensor(w,device='cuda').long()
    cells=[[np.where(tr&(u==i)&(w==j))[0] for j in range(40)] for i in USERS]
    rng=np.random.default_rng(seed)
    batches=[np.concatenate([rng.choice(row[j],2,False) for row in cells for j in pair]) for pair in [rng.choice(40,2,False) for _ in range(500)]]
    assert len(np.unique(batches))==1199
    for arm in ['C0','C1','C2','C3','C4','C5']:
        path=out/f'{arm}_{seed}_{f}.npy'
        if path.exists():continue
        torch.manual_seed(seed)
        if arm=='acc':
            net=IdentityEncoder(40).cuda()
            classifier=net.classifier.weight
            params=list(net.parameters())
        else:
            net=ResidualPredictor(64,True).cuda()
            last=net.head[2]
            net.head[2]=nn.Identity()
            classifier=nn.Parameter(torch.randn(10,64,device='cuda'))
            params=[*net.parameters(),*last.parameters(),classifier]
        opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
        mask=torch.ones((40,80),device='cuda',dtype=torch.bool)
        for j in batches:
            h=net(X[j],mask)
            loss=identity_loss(h,classifier,ids[j],words[j])
            if arm in ('C3','C4','C5'):
                z=F.normalize(h,dim=1).reshape(10,2,2,64)
                p=F.normalize(z.mean(2),dim=-1).transpose(0,1)
                logits=16*(p@p.flip(0).transpose(1,2))
                loss=loss+.25*F.cross_entropy(logits.flatten(0,1),torch.arange(10,device='cuda').repeat(2))
            a=valid[j]
            if arm in ('C1','C2','C4','C5') and a.any():
                pred=last(h[a])
                t=y[donor[j[a]] if arm in ('C2','C5') else j[a]]
                loss=loss+.5*(F.huber_loss(pred[:,:7],t[:,:7])+F.huber_loss(pred[:,7:],t[:,7:]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            z=torch.cat([net(b,mask[:len(b)]) for b in X.split(40)])
            assert torch.isfinite(z).all()
            np.save(path,z.cpu().numpy())
        print(seed,f,arm,valid.sum(),flush=True)
if __name__=='__main__':
    for seed in (42,43,44):
        for f in range(1):train(seed,f)
