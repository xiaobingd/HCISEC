from paired47 import *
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
def score(x):
    s=x-np.stack([np.delete(x,j,axis=2).max(2) for j in range(10)],2)
    tau=np.array([np.nextafter(np.quantile(b[mask],.95,method='higher'),np.inf) for b in s[:,c]])
    def measure(ids,sel):
        z=s[sel,np.searchsorted(ev,ids)]-tau[sel,None]
        return np.array([[m[k] for k in keys] for j in range(10) for m in [independent_metrics(U[ids]==j+1,z[:,j],0)]])
    return np.array([measure(q,np.zeros(len(q),int))]+[measure(test,(np.searchsorted(words,W[test])+r)%11+1) for r in range(11)])
results={}
for seed in (42,43,44):
    a,t,g,h=np.mean([np.load(out/f'{seed}_{f}.npy') for f in range(3)],0)
    d=(norm(g)+norm(h))/2
    for name,z in [('A0',a),('Cycle',a),('A2',t),('Both',t)]:
        if name in ['Cycle','Both']:
            scale=np.array([[b[mask[:,j],j].std() for j in range(10)] for b in z[:,c]])
            z=z+.5*d*scale[:,None,:]
        r=score(z)*100
        results.setdefault(name,[]).append(np.stack([r[0],r[1],r[2:].mean(0)]))
for k,v in results.items():
    a=np.array(v)
    print(k,a.mean((0,2)).round(4))
    results[k]=dict(users=a.mean(0).round(5).tolist(),seeds=a.mean(2).round(5).tolist())
Path('result47.json').write_text(json.dumps(results,separators=(',',':')))
