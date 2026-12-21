import numpy as np,json
from pathlib import Path
from sklearn.metrics import roc_curve,roc_auc_score
from sklearn.linear_model import LogisticRegression
import sys
d=np.load(sys.argv[1])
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
    audit.append([float(k) for k in (raw[pos].mean(),raw[neg].mean(),no_self[neg].mean(),roc_auc_score(pos[q],raw[q]),(v[pos].argmax(1)==i).mean(),(v[pos,i]-np.delete(v[pos],i,1).max(1)).mean(),(v[neg,i]-np.delete(v[neg],i,1).max(1)).mean())])
    audit[-1].extend([float(np.quantile(raw[neg],.95)),float((v[neg].argmax(1)==i).mean())])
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
        if k not in ["P1","peak","wrong","both"]:continue
        train=np.vstack([v[k][cal] for j,v in enumerate(features) if i!=j])
        labels=np.concatenate([u[cal]==j+1 for j in range(10) if i!=j])
        pred=LogisticRegression(C=.1,class_weight='balanced',max_iter=500).fit(train,labels).decision_function(X)
        predictions[k]=pred
        row[k]=stats(pred,u==i+1,cal,q,True)
        threshold=np.sort(pred[q&(u==i+1)])[6]
        row[k].append(int((pred[q&(u!=i+1)]>=threshold).sum()))
print(json.dumps(dict(rows=out,audit=audit)))
