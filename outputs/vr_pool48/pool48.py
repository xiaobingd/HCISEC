from core import *
out=Path('paired47')
keys=['FAR','FRR','HTER','EER','AUC']
c=np.searchsorted(ev,cal)
mask=U[cal,None]!=USERS
def norm(x):
    b=x[:,c]
    r=np.empty_like(x)
    for j in range(10):
        v=b[:,mask[:,j],j]
        r[:,:,j]=(x[:,:,j]-v.mean(1,keepdims=True))/v.std(1,keepdims=True).clip(1e-7)
    return r
def make(s,ids,mode):
    x=s[np.searchsorted(ev,ids)]
    result=[]
    for j in range(10):
        other=np.delete(np.arange(10),j)
        y=U[ids]==j+1
        v=x[:,j]
        if mode in ('keep','drop'):
            diff=v[:,None]-np.stack([x[:,other[other!=k]].max(1) for k in other],1)
            m=U[ids,None]==other+1
            gen=diff[y].ravel()
            if mode=='drop':neg=diff[m]
            else:
                gen=np.repeat(gen,8)
                neg=diff[~y][~m[~y]]
            assert len(neg)==(~y).sum()*(1 if mode=='drop' else 8)
        else:
            if mode=='all':v=v-x[:,other].max(1)
            gen,neg=v[y],v[~y]
        result.append((gen,neg))
    return result
def evaluate(s):
    z={}
    for mode in ('all','none','keep','drop'):
        tau=np.nextafter(np.quantile(np.concatenate([b for _,b in make(s,cal,mode)]),.95,method='higher'),np.inf)
        if mode=='all':base=tau
        rows=[]
        for g,b in make(s,q,mode):
            m=independent_metrics(np.arange(len(g)+len(b))<len(g),np.r_[g,b],tau)
            rows.append([m[k] for k in keys]+[(b>=base).mean(),(g<base).mean()])
        z[mode]=np.array(rows)*100
    assert np.allclose(z['keep'][:,6],z['drop'][:,6])
    return z
results={}
for seed in (42,43,44):
    a,t,g,h=np.mean([np.load(out/f'{seed}_{f}.npy') for f in range(3)],0)
    d=(norm(g)+norm(h))/2
    for name,z in [('A0',a),('Cycle',a),('A2',t),('Both',t)]:
        if name in ['Cycle','Both']:
            scale=np.array([[b[mask[:,j],j].std() for j in range(10)] for b in z[:,c]])
            z=z+.5*d*scale[:,None,:]
        for mode,r in evaluate(z[0]).items():
            results.setdefault(name+'_'+mode,[]).append(r)
        prev=json.loads(Path('result47.json').read_text())[name]['seeds'][seed-42][0]
        assert np.allclose(results[name+'_all'][-1].mean(0)[:5],prev,atol=.0001)
for k,v in results.items():
    a=np.array(v)
    print(k,a.mean((0,1)).round(3),flush=True)
    results[k]=dict(users=a.mean(0).round(4).tolist(),seeds=a.mean(1).round(4).tolist())
Path('pool48.json').write_text(json.dumps(results,separators=(',',':')))
