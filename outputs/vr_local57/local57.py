from pathlib import Path
import json,numpy as np
from scipy.stats import rankdata
src=Path("core.py").read_text()
for l,r in [('USERS=', 'class Student'),('def space(', 'def finetune('),('def dual_column(', 'def conv('),('def independent_metrics(', 'def identity_loss('),('folds=[[','def load(')]:
 exec(src[src.index(l):src.index(r,src.index(l))])
from scipy.ndimage import uniform_filter1d
from scipy.stats import spearmanr
import itertools
labels=np.load('labels57.npz')
assert np.array_equal(idx,labels['idx'])
Y=labels['Y'].astype(float)
scores={};diag={}
def pool(r):
 return np.concatenate([r.mean(1),r.std(1),*np.quantile(r,[.1,.5,.9],axis=1),np.diff(r,axis=1).std(1)],1)
for fold in range(3):
 held=np.isin(w,folds[fold]);fit=~held
 n=np.load(f'normalization_fold{fold}_private.npz')
 assert np.array_equal(n['fit_indices'],idx[fit])
 x=((raw[idx]-n['mean'][None,:,None])/n['std'][None,:,None]).transpose(0,2,1)
 assert V[np.r_[idx,ev]].all()
 v=uniform_filter1d(x,5,axis=1)
 X=np.concatenate([x,v],2).astype(np.float32)
 del x,v
 a=ref['embeddings'][fold][held].astype(float)
 b=np.load(f'ref{fold}.npy').astype(float)
 def score(key,h=None):
  tr,te=a,b
  if h is not None:
   tr=unit(np.c_[a,.5*h[:len(idx)][held]])
   te=unit(np.c_[b,.5*h[len(idx):]])
  _,z,_,anchor=space(tr,te,u[held],w[held])
  ans=np.column_stack([dual_column(z,np.searchsorted(ev,reg[j]),anchor[j]) for j in range(10)])
  scores.setdefault(key,[]).append(ans)
 score('ACC192')
 for tag in ['local','wrong_user','wrong_window']:
  d=np.load(f't_42_{fold}.npz')
  J=np.arange(len(idx))
  if tag!='local':
   ok=d['mask']
   assert np.array_equal(d['indices'],idx) and not held[ok].any()
   J[ok]=d['P4_donor' if tag=='wrong_user' else 'P5_donor'][ok]
   assert np.array_equal(np.sort(J[ok]),np.flatnonzero(ok)) and (J[ok]!=np.flatnonzero(ok)).all()
   assert (w[J[ok]]==w[ok]).all() and ((u[J[ok]]==u[ok])==(tag=='wrong_window')).all()
  H=[]
  for k in range(3):
   y=Y[J,:,k].copy()
   y[~d['mask']]=np.nan
   m=np.isfinite(y)
   A=X[m].astype(float);tgt=y[m]
   mu=A.mean(0);A-=mu
   R=np.kron(np.array([[2,1],[1,2]])/3,np.eye(147))
   beta=np.linalg.solve(A.T@A+len(A)*.1*R,A.T@(tgt-tgt.mean()))
   del A
   def predict(j):
    xx=((raw[j]-n['mean'][None,:,None])/n['std'][None,:,None]).transpose(0,2,1)
    vv=uniform_filter1d(xx,5,axis=1)
    return xx@beta[:147]+vv@beta[147:]
   pred=np.vstack([X@beta]+[predict(j) for j in np.array_split(ev,24)])-mu@beta+tgt.mean()
   h=pool(pred[:,:,None]);h=(h-h[:len(idx)][fit].mean(0))/h[:len(idx)][fit].std(0).clip(1e-8)
   H.append(h)
   if tag=='local':score(['pitch','spacing','period'][k],unit(h))
   def cells(values):
    return np.array([[np.nanmean(values[(u==i)&(w==j)]) for i in USERS] for j in folds[fold]])
   p=cells(pred[:len(idx)]);t=cells(Y[:,:,k])
   pairs=list(itertools.permutations(range(4),2))
   def corr(l,r):return np.mean([spearmanr(l[i],r[j]).statistic for i,j in pairs])
   diag.setdefault(tag,[]).append([corr(t,t),corr(p,t),corr(p,p)])
  score(tag,unit(np.hstack(H)))
 del X
 print(fold,flush=True)
for arm in ['A1','A2']:
 scores[arm]=[np.load(f'{arm}_{seed}_{f}.npy') for seed in [42,43,44] for f in range(3)]
def evalscore(s):
 s=s-np.stack([np.delete(s,j,1).max(1) for j in range(10)],1)
 out=[]
 for _,a,b in trials:
  tau=np.nextafter(np.quantile(s[np.searchsorted(ev,a)][U[a,None]!=USERS],.95,method='higher'),np.inf)
  out.append([[m[k]*100 for k in ['FAR','FRR','HTER','EER','AUC']] for j in range(10) for m in [independent_metrics(U[b]==j+1,s[np.searchsorted(ev,b),j],tau)]])
 return np.stack([out[0],np.mean(out[1:],0)])
res={}
for key,arr in scores.items():
 rows=np.mean([evalscore(np.mean(arr[j:j+3],0)) for j in range(0,len(arr),3)],0)
 res[key]=dict(users=rows.tolist(),mean=rows.mean(1).tolist())
 print(key,rows.mean(1).round(3))
diag={k:np.array(v).reshape(3,3,3).tolist() for k,v in diag.items()}
print(np.mean(diag['local'],0))
Path('local57').mkdir(exist_ok=True)
Path('local57/result.json').write_text(json.dumps(dict(metrics=res,diag=diag),allow_nan=False))
