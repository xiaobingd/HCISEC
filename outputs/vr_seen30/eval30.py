from net30 import *
import time
assert len(set(zip(u,w,r)))==3199
def evaluate(z):
    _,b,_,anchor=space(z[fit],z,u[fit],w[fit])
    rows=[]
    for g in range(10):
        gal=np.arange(g,40,10)
        reg=np.array([[np.where((u==i)&(w==j)&(r==3))[0] for j in gal] for i in USERS])
        cal=r==4
        q=(r>=5)&~np.isin(w,gal)
        assert reg.shape==(10,4,1) and q.sum()==1080 and cal.sum()==400
        assert not set(w[q])&set(w[reg].ravel())
        def dual(h):return np.column_stack([dual_column(b,reg[i],h[i]) for i in range(10)])
        group=[]
        for a in (dual(anchor*0),dual(anchor),b@anchor.T):
            a=a-np.stack([np.delete(a,i,1).max(1) for i in range(10)],1)
            cut=np.nextafter(np.quantile(a[cal][u[cal,None]!=USERS],.95,method='higher'),np.inf)
            group.append([[m[k] for k in ['FAR','FRR','HTER','EER','AUC']] for i in range(10) for m in [independent_metrics(u[q]==i+1,a[q,i],cut)]])
        rows.append(group)
    return np.array(rows)*100
for arm in ['C0','C1','C2','C3','C4','C5']:
    res=[]
    for seed in (42,43,44):
        def read(k):
            p=(Path('seen29') if k=='acc' else out)/f'{k}_{seed}_0.npy'
            while not p.exists():time.sleep(2)
            return unit(np.load(p).astype(float))
        z=read('acc')
        if arm!='acc':z=unit(np.c_[z,.5*read(arm)])
        res.append(evaluate(z))
    for j,a in enumerate(np.array(res).transpose(2,0,1,3,4)):
        for i,v in enumerate(np.vstack([a.mean((0,1,2)),a.mean((1,2)),a.mean((0,1)),a.mean((0,2))])):
            print('R',arm,j,i,*v.round(4))
