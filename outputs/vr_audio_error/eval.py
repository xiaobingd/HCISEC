import sys,json,numpy as np
from pathlib import Path
from sklearn.metrics import roc_curve

def stats(s,who,calmask,testmask,bal=False):
    neg=s[calmask&~who];pos=s[calmask&who]
    def criterion(t):
        a=(neg>t).mean();b=(pos<=t).mean()
        return max(a,b),a+b,a
    cut=min(np.unique(np.r_[-np.inf,neg,pos]),key=criterion) if bal else np.quantile(neg,.95,method='higher')
    fp,tp,_=roc_curve(who[testmask],s[testmask],drop_intermediate=False)
    return [int((s[testmask&~who]>cut).sum()),int((s[testmask&who]<=cut).sum()),round(float(np.interp(0,fp+tp-1,fp)),6)]
def zscore(v,m):
    return (v-v[m].mean(0))/np.maximum(v[m].std(0),1e-8)
def dual(z):
    return .75*z[:,0]+.125*(z[:,1]+z[:,2])



root=Path(sys.argv[1]);p=root/'work/vr_audio_error'
m=np.load(p/'keys.npz')
u,w,r=(m[k] for k in ['u','w','r'])
q=r>=5;cal=~q
assert q.sum()==1200 and cal.sum()==800
e=[np.load(p/f'error{i}.npz') for i in range(1,11)]
real,temp=[np.stack([a[k] for a in e]) for k in ['real','template']]
def diagnostic(v):
    rows=[]
    for i,x in enumerate(v):
        who=q&(u==i)
        pos=x[who,None]
        neg=np.stack([x[q&(u!=i)&(w==j)] for j in w[who]])
        swap=np.delete(v,i,axis=0)[:,who].T
        win=lambda a:float(((pos<a)+.5*(pos==a)).mean())
        rows.append([float(pos.mean()),float(neg.mean()),win(neg),win(swap),float((pos[:,0]<swap.min(1)).mean())])
    return rows
res={'real10':diagnostic(real),'template10':diagnostic(temp)}
sel=np.concatenate([np.load(root/f'work/vr_persononly/private{i}.npz')['r'] for i in range(1,11)])>=3
wrong,static=[np.stack([a[k] for a in e]) for k in ['wrong','static']]
res.update(wrong10=diagnostic(wrong),static10=diagnostic(static))
for n in (5,7,10):
    if not (p/f'T3_{n}.npz').exists():continue
    cache=[np.load(p/f'T3_{i}.npz') for i in range(1,n+1)]
    c=np.stack([d['err'][sel] for d in cache])
    scale=lambda a:np.stack([zscore(v,cal&(u!=i)) for i,v in enumerate(a)])
    res[f'cycle{n}']=diagnostic(c)
    res[f'zcycle{n}']=diagnostic(scale(c))
    res[f'wrongmix{n}']=diagnostic(scale(c)+scale(wrong[:n]))
    res[f'staticmix{n}']=diagnostic(scale(c)+scale(static[:n]))
    res[f'templatemix{n}']=diagnostic(scale(c)+scale(temp[:n]))
    res[f'oracle{n}']=diagnostic(scale(c)+scale(real[:n]))
    for i,d in enumerate(cache):
        who=u==i;bg=cal&~who
        z=lambda a:zscore(a,bg)
        rel=lambda a:z(np.delete(a[:n],i,axis=0).min(0)-a[i])
        b=z(dual(d['z'][sel]))
        rc=rel(c);rt=rel(temp)
        for k,v in dict(base=b,cycleMin=b+.1*rc,audioMin=b+.1*rt,both=b+.05*(rt+rc),wrong=b+.05*(rc+rel(wrong)),static=b+.05*(rc+rel(static)),offline=b+.05*(rc+rel(real))).items():
            res.setdefault(f'{k}_{n}',[]).append(stats(v,who,cal,q,True))
for k,v in res.items():
    print(k,np.round(np.mean(v,0),5) if '_' not in k else np.round(np.sum(v,0),5))
(root/'outputs/vr_audio_error/summary.json').write_text(json.dumps(res))