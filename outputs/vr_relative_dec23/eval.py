import numpy as np,json,sys
from pathlib import Path
def evaluate(x,y,cal):
    p=x[cal&y];n=x[cal&~y]
    t=np.unique(np.r_[-np.inf,p,n])
    a=(n[:,None]>t).mean(0);b=(p[:,None]<=t).mean(0)
    cut=t[np.lexsort((a,a+b,np.maximum(a,b)))[0]]
    p=x[~cal&y];n=x[~cal&~y]
    assert (len(p),len(n))==(120,1080)
    t=np.unique(np.r_[p,n])[::-1]
    f=1-np.searchsorted(np.sort(n),t,side='right')/len(n)
    g=np.searchsorted(np.sort(p),t,side='right')/len(p)
    return [int((n>cut).sum()),int((p<=cut).sum()),float(np.interp(0,np.r_[f-g,1],np.r_[f,1]))]
def run(base,e,u,cal,shared=None):
    out={}
    for i in range(10):
        y=u==i+1
        bg=cal&~y
        def z(v):return (v-v[bg].mean())/max(1e-9,v[bg].std())
        rest=np.delete(e,i,axis=1)
        m=z(rest.min(1)-e[:,i])
        a=z(base[:,i])
        scores=dict(base=a,relative=m,own=a-.1*z(e[:,i]),mean=a+.1*z(rest.mean(1)-e[:,i]),min=a+.1*m)
        if shared is not None:scores['shared']=a+.1*z(shared-e[:,i])
        out[f'U{i+1:02d}']={k:evaluate(x,y,cal) for k,x in scores.items()}
    return out
if __name__=='__main__':
    with np.load(sys.argv[1]) as d:
        u=d['user'];w=d['word'];cal=np.arange(len(u))<int(d['ncal'])
        for mask,r in [(cal,2),(~cal,3)]:
            counts=np.unique(np.stack([u[mask],w[mask]],1),axis=0,return_counts=True)[1]
            assert len(counts)==400 and (counts==r).all()
        out=run(d['scores'],d['inferred'],u,cal,d['shared_inferred'])
    Path(sys.argv[2]).write_text(json.dumps(out))
    print(json.dumps(out))