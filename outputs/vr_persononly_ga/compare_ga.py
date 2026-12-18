"""Previous and closed-set protocols. Calibration uses repetitions 4-5 only."""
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
        assert len(a)==120 and len(b) in (240,1080)
        vals=np.unique(np.r_[-np.inf,a,b])
        fr=np.searchsorted(np.sort(a),vals,'right')/len(a)
        fa=1-np.searchsorted(np.sort(b),vals,'right')/len(b)
        return [int((b>t).sum()),int((a<=t).sum()),round(float(np.interp(0,fr-fa,fr)),6)]
    result={}
    def whiten(mask):
        z=unit((x-x[mask].mean(0))/np.maximum(x[mask].std(0),.005))
        a=np.concatenate([z[mask&(u==i)]-z[mask&(u==i)].mean(0) for i in np.unique(u[mask])])
        l,v=np.linalg.eigh(a@a.T)
        v=(v[:,l>1e-5].T@a)/np.sqrt(l[l>1e-5,None])
        z=unit(z+(z@v.T)@((1/np.sqrt(1+l[l>1e-5]/(l.sum()/z.shape[1]))-1)[:,None]*v))
        return z
    def branches(i,z):
        raw=score(z,i)
        d={'ACC':raw}
        for key in ['A1','A2','A3']:
            with np.load(p/f'{key}_{i}.npz') as f:
                g,c=f['ga'],f['ca']
                d[key+'_G']=g
                d[key+'_AG']=.75*raw+.25*g
                d[key+'_AGC']=.75*raw+.125*(g+c)
        return d
    ids=np.arange(1,11)
    zall=whiten(fit)
    closed={i:branches(i,zall) for i in ids}
    for target in ids:
        rot=(np.arange(10)+target-1)%10+1
        attacks=rot[1:3];calid=rot[3];base=rot[4:]
        z=whiten(fit&np.isin(u,base))
        old={i:branches(i,z) for i in [*base,calid,target]}
        for name,data in [('previous',old),('closed',closed)]:
            row=result.setdefault(name,{}).setdefault(f'U{target:02d}',{})
            for key in data[target]:
                pp=[];nn=[]
                for i in ([*base,calid] if name=='previous' else ids):
                    s=data[i][key]
                    pp.extend(s[cal&(u==i)])
                    other=((u==calid) if i!=calid else np.isin(u,base)) if name=='previous' else u!=i
                    nn.extend(s[cal&other])
                cut=threshold(pp,nn)
                neg=q&(np.isin(u,attacks) if name=='previous' else u!=target)
                row[key]=metrics(data[target][key],q&(u==target),neg,cut)
    print(json.dumps(result))
evaluate()
