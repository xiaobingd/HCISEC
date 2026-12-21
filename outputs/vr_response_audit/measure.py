import numpy as np,json,itertools,sys
from pathlib import Path
p=Path(__file__).parent
D=[np.load(p/f'h{i}.npz') for i in range(1,11)]
keys=[{tuple(x):j for j,x in enumerate(d['keys'])} for d in D]
words=[w for w in range(40) if all((w,r) in t for t in keys for r in range(3))]
def read(k):
    return np.stack([d[k][[[t[w,r] for r in range(3)] for w in words]] for t,d in zip(keys,D)])
x,a=read('x'),read('a')
def unit(z):
    v=z-z.mean(-2,keepdims=True)
    return v/np.maximum(np.linalg.norm(v,axis=-2,keepdims=True),1e-8)
def corr(z):
    return (unit(x)*unit(z)).sum(-2)
true=corr(a)
wrong=(corr(np.roll(a,1,2))+corr(np.roll(a,2,2)))/2
delta=true-wrong
sign=np.array(list(itertools.product((-1,1),repeat=10)))
effect=delta.mean((1,2))
null=np.einsum('su,uab->sab',sign,effect)/10
obs=effect.mean(0)
padj=(null.max((1,2))[:,None,None]>=obs-1e-10).mean(0)
out=dict(words=words,paired=true.mean((0,1,2)).tolist(),wrong=wrong.mean((0,1,2)).tolist(),delta=obs.tolist(),p=padj.tolist(),subjects=effect.mean((1,2)).tolist())
# Same-word individual trials, and odd/even cross-word averages with first two vs third repetition
def test(z):
    b=z[:,:,:2].mean(2).reshape(10,len(words),-1)
    c=z[:,:,2].reshape(b.shape)
    def win(v,w):
        d=((v[:,None]-w[None,:])**2).mean(-1)
        return ((d>d[np.arange(10),np.arange(10)][:,None,:]).sum(1)/9).mean(1)
    same=win(b,c)
    halves=np.arange(len(words))%2
    cross=np.mean([win(b[:,halves==i].mean(1,keepdims=True),c[:,halves!=i].mean(1,keepdims=True)) for i in (0,1)],0)
    return [same.mean(),cross.mean(),same.tolist(),cross.tolist()]
xm=x.mean(-2);am=a.mean(-2)
shape=lambda z:z-z.mean((-2,-1),keepdims=True)
out['tests']={k:test(v) for k,v in dict(acc=xm,shape=shape(xm),audio=am,ratio=shape(xm-am),paired=true).items()}
out['bands']=[test(shape(xm)[...,i])[:2] for i in range(8)]
# Non-overlapping word halves, permute subjects in the second half for null
rng=np.random.default_rng(42)
def agreement(v):
    a=v[:,::2].mean(1).reshape(10,-1);b=v[:,1::2].mean(1).reshape(10,-1)
    a=a-a.mean(0);b=b-b.mean(0)
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
g=agreement(delta.mean(2))
out['consistency']=g
da=delta.mean(2)
out['consistency_p']=(1+sum(agreement(np.where((np.arange(len(words))%2)[None,:,None,None],da[rng.permutation(10)],da))>=g for _ in range(9999)))/10000
# Identical search budget for true and shuffled pairs at 20ms steps.
def lag(y):
    return np.maximum.reduce([(unit(x[...,12:-12,:])*unit(y[...,12+h:37+h,:])).sum(-2) for h in range(-12,13,2)])
dl=lag(a)-.5*(lag(np.roll(a,1,2))+lag(np.roll(a,2,2)))
el=dl.mean((1,2))
nl=np.einsum('su,uab->sab',sign,el)/10
out['lag']=el.mean(0).tolist()
out['lag_p']=(nl.max((1,2))[:,None,None]>=el.mean(0)-1e-10).mean(0).tolist()
out['lag_subjects']=el.mean((1,2)).tolist()
Path(sys.argv[1]).write_text(json.dumps(out))
print(len(words),out['subjects'],g,out['consistency_p'])
print(np.round(np.array([obs.mean(0),padj.min(0)]),4))
print({k:np.round(v[:2],4).tolist() for k,v in out['tests'].items()})
print(out['bands'])
