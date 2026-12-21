import numpy as np,json
from pathlib import Path
from sklearn.metrics import roc_curve,roc_auc_score
from sklearn.linear_model import LogisticRegression
d=np.load(Path(__file__).with_name('rel_private.npz'))
zs,m,u,w,r=[d[k] for k in ['zs','matrix','u','w','r']]
cal=(r>=3)&(r<5);q=r>=5
assert m.shape==(10,10,3199) and q.sum()==1200
def dyn(z):
    b,g,c=z.T
    return np.c_[z,(g-c)*np.tanh(b),abs(g-c),abs(b-g),abs(b-c)]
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


features=[];audit=[];out={}
for i,z in enumerate(zs):
    bg=cal&(u!=i+1)
    v=m[:,i].T
    raw=v[:,i]-np.delete(v,i,1).mean(1)
    pos=q&(u==i+1);neg=q&(u!=i+1)
    # Exclude probe owner's generator only for a diagnostic, never a decision.
    no_self=(9*raw+v[np.arange(len(u)),u-1]-v[:,i])/8
    audit.append([float(k) for k in (raw[pos].mean(),raw[neg].mean(),no_self[neg].mean(),roc_auc_score(pos[q],raw[q]),(v[pos].argmax(1)==i).mean())])
    v=zscore(v,bg)
    def rel(j):
        rest=np.delete(v,j,1)
        return zscore(np.c_[v[:,j]-rest.mean(1),v[:,j]-rest.max(1)],bg)
    a=rel(i)
    features.append(dict(P1=dyn(z),mean=np.c_[dyn(z),a[:,0]],peak=np.c_[dyn(z),a[:,1]],both=np.c_[dyn(z),a],wrong=np.c_[dyn(z),rel((i+1)%10)],only=a,own=np.c_[dyn(z),v[:,i]]))
for i,z in enumerate(zs):
    row=out[f'U{i+1:02d}']={}
    row['ACC']=stats(z[:,0],u==i+1,cal,q,True)
    predictions={}
    for k,X in features[i].items():
        train=np.vstack([v[k][cal] for j,v in enumerate(features) if i!=j])
        labels=np.concatenate([u[cal]==j+1 for j in range(10) if i!=j])
        pred=LogisticRegression(C=.1,class_weight='balanced',max_iter=500).fit(train,labels).decision_function(X)
        predictions[k]=pred
        row[k]=stats(pred,u==i+1,cal,q,True)
    # Exploratory constrained operating point: neither calibration error may exceed P1.
    pos=cal&(u==i+1);neg=cal&~pos
    def rates(v):
        cuts=np.unique(np.r_[-np.inf,v[cal]])
        fa=720-np.searchsorted(np.sort(v[neg]),cuts,'right')
        fr=np.searchsorted(np.sort(v[pos]),cuts,'right')
        return cuts,fa,fr
    b=predictions['P1']
    cuts,fa,fr=rates(b)
    j=np.lexsort((fa,fa+9*fr,np.maximum(fa,9*fr)))[0]
    for key in ['peak','both','wrong']:
        best=(fa[j]+9*fr[j],0,fa[j])
        v,t=b,cuts[j]
        for weight in [.25,.5,.75,1.]:
            mix=b+weight*(predictions[key]-b)
            c,x,y=rates(mix)
            for l in np.flatnonzero((x<=fa[j])&(y<=fr[j])):
                cost=(x[l]+9*y[l],weight,x[l])
                if cost<best:
                    best=cost;v,t=mix,c[l]
        fp,tp,_=roc_curve(u[q]==i+1,v[q],drop_intermediate=False)
        row['guard_'+key]=[int((v[q&(u!=i+1)]>t).sum()),int((v[q&(u==i+1)]<=t).sum()),round(float(np.interp(0,fp+tp-1,fp)),6)]
# Identity permutation statistic of same-target genuine minus impostor mean score
gap=np.array([v[:,q&(u==i+1)].mean(1)-v[:,q&(u!=i+1)].mean(1) for i,v in enumerate(m.transpose(1,0,2))])
rng=np.random.default_rng(42)
null=gap[np.arange(10),rng.random((9999,10)).argsort(1)].mean(1)
print(json.dumps(dict(rows=out,audit=audit,p=float((1+(null>=gap.diagonal().mean()).sum())/10000))))
