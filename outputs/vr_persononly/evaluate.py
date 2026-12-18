"""Subject-only prototypes. No query from any final attacker used for calibration."""
import numpy as np,json,sys,time
from pathlib import Path
p=Path(__file__).parent
def unit(x):return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
def stats(x):
    return np.concatenate([x.mean(-1),x.std(-1),*(v.mean(-1) for v in np.split(x,4,-1))],1).reshape(len(x),-1)
def evaluate():
    xx=[];labels=[]
    for i in range(1,11):
        with np.load(p/f'private{i}.npz') as d:
            xx.append(stats(d['x'].astype(np.float32)/127.5-1))
            labels.extend((i,w,r) for w,r in zip(d['w'],d['r']))
    u,w,r=np.array(labels).T
    assert len(set(labels))==len(labels)==3199
    x=np.concatenate(xx)
    fit=r<3;cal=(r>=3)&(r<5);q=r>=5
    def score(z,i):
        m=fit&(u==i)
        t=unit(np.stack([z[m&(w==j)].mean(0) for j in range(40)]))
        return (t[w]*z).sum(-1)
    def threshold(pos,neg):
        a=np.unique(np.r_[-np.inf,pos,neg])
        fr=np.searchsorted(np.sort(pos),a,side='right')/len(pos)
        fa=1-np.searchsorted(np.sort(neg),a,side='right')/len(neg)
        return a[np.lexsort((fa,fa+fr,np.maximum(fa,fr)))[0]]
    def metrics(s,own,neg,t):
        a=s[own];b=s[neg]
        assert len(a)==120 and len(b)==240
        vals=np.unique(np.r_[-np.inf,a,b])
        fr=np.searchsorted(np.sort(a),vals,'right')/len(a)
        fa=1-np.searchsorted(np.sort(b),vals,'right')/len(b)
        return [int((b>t).sum()),int((a<=t).sum()),round(float(np.interp(0,fr-fa,fr)),6)]
    methods=['A0']+sys.argv[1:]
    ans={}
    for target in range(1,11):
        rot=(np.arange(10)+target-1)%10+1
        attacks=rot[1:3];calid=rot[3];base=rot[4:]
        assert len(set(rot))==10
        # Background-only centering and shrinkage whitening.
        mask=fit&np.isin(u,base)
        z=unit((x-x[mask].mean(0))/np.maximum(x[mask].std(0),.005))
        a=np.concatenate([z[fit&(u==i)]-z[fit&(u==i)].mean(0) for i in base])
        l,v=np.linalg.eigh(a@a.T)
        v=(v[:,l>1e-5].T@a)/np.sqrt(l[l>1e-5,None])
        z=unit(z+(z@v.T)@((1/np.sqrt(1+l[l>1e-5]/(l.sum()/z.shape[1]))-1)[:,None]*v))
        raw={i:score(z,i) for i in [*base,calid,target]}
        row=ans[f'U{target:02d}']={}
        for key in methods:
            def branch(i):
                if key=='A0':return raw[i]
                with np.load(p/f'{key}_{i}.npz') as d:
                    return .75*raw[i]+.125*(d['ga']+d['ca'])
            # Calibration identity versus each Base identity in both directions.
            pp=[];nn=[]
            for i in [*base,calid]:
                s=branch(i)
                pp.extend(s[cal&(u==i)])
                nn.extend(s[cal&((u==calid) if i!=calid else np.isin(u,base))])
            assert len(pp)==560 and len(nn)==960
            cut=threshold(pp,nn)
            row[key]=metrics(branch(target),q&(u==target),q&np.isin(u,attacks),cut)
        print(target,row,flush=True)
    (p/('scores_public.json' if len(methods)>1 else 'A0.json')).write_text(json.dumps(ans))
if __name__=='__main__':
    if len(sys.argv)>1:
        for method in sys.argv[1:]:
            for i in range(1,11):
                while not (p/f'{method}_{i}.npz').exists():time.sleep(6)
        time.sleep(1)
    evaluate()