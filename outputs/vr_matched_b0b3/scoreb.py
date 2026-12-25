from crossb import *
allrows=[]
for seed in (42,43,44):
    s=np.mean([np.load(f'B_{seed}_{f}.npy') for f in range(3)],0)
    n=len(cal)
    def norm(s):
        out=s.copy()
        for j in range(10):
            b=s[:,:n,j][:,U[cal]!=j+1]
            out[:,:,j]=(s[:,:,j]-b.mean(1)[:,None])/b.std(1)[:,None].clip(1e-7)
        return out
    base,aux,gen,cyc=map(norm,s)
    dual=(gen+cyc)/2
    for arm,z in enumerate([base,base+.5*dual,base+.5*aux,base+.25*(dual+aux)]):
        v=z-np.stack([np.delete(z,j,axis=2).max(2) for j in range(10)],2)
        v=norm(v)
        cut=np.nextafter(np.quantile(v[:,:n][:,U[cal,None]!=USERS],.95,method='higher'),np.inf)
        for shift in range(4):
            a=v[[(gal.index(w)+shift)%4 for w in W[query]],n+np.arange(len(query))]
            for j in range(10):
                m=independent_metrics(U[query]==j+1,a[:,j],cut)
                allrows.append([seed,arm,shift,j+1,*[100*m[k] for k in ['FAR','FRR','HTER','EER','AUC']]])
d=np.array(allrows).reshape(3,4,4,10,9)[...,4:]
for arm in range(4):
    for k,t in enumerate([d[:,arm,0],d[:,arm,1:].mean(1)]):
        for j,row in enumerate(np.concatenate([t.mean((0,1))[None],t.mean(1),t.mean(0)])):
            print('BB',arm,k,j,*np.round(row,4))
