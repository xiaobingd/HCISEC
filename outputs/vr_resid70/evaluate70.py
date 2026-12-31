from core import *
torch.set_num_threads(1)
out=Path('resid70');out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()

diagnostics=[]
def decompose(x,y):
 X,Y=x[2].astype(float),y[2].astype(float)
 mx,my=X.mean(0),Y.mean(0)
 gram=(X-mx).T@(X-mx)
 B=np.linalg.solve(gram+np.eye(64)*np.trace(gram)/64,(X-mx).T@(Y-my))
 shared=[(v-mx)@B for v in x[:2]]
 res=[y[i]-my-shared[i] for i in range(2)]
 r2=1-(res[0]**2).sum()/((y[0]-my)**2).sum()
 return list(map(unit,res)),list(map(unit,shared)),r2
def space(train,test,u,w):
    cells=[[train[(u==i)&(w==word)] for word in np.unique(w)] for i in USERS]
    means=np.array([[x.mean(0) for x in row] for row in cells])
    noise=(means-means.mean(1,keepdims=True)).reshape(-1,train.shape[1])
    _,s,axes=np.linalg.svd(noise,full_matrices=False)
    correction=(1/np.sqrt(1+s*s/((s*s).sum()/320))-1)[:,None]*axes
    def transform(x):
        return unit(x+(x@axes.T)@correction)
    anchor=unit(np.array([[transform(x).mean(0) for x in row] for row in cells]).mean(1))
    return test,transform(test),None,anchor


for f in range(3):
 held=np.isin(w,folds[f])
 n=np.load(f'normalization_fold{f}_private.npz')
 assert np.array_equal(n['fit_indices'],idx[~held])
 a=ref['embeddings'][f][held].astype(float)
 b=np.load(f'ref{f}.npy').astype(float)
 scale=.5/np.sqrt(2)
 cache={}
 def features(name,s):
  if (name,s) not in cache:
   if name=='Gap':
    m=ResidualPredictor(64,True)
    m.head[2]=nn.Identity()
    m.load_state_dict(load(f'fusion67/Gap_{s}_{f}.pt'))
   else:
    m=build(s,f,name,None,None,None)
    m.head[2]=nn.Identity()
   cache[name,s]=[unit(encode(m.eval(),j,n['mean'][None,:,None],n['std'][None,:,None])) for j in (idx[held],ev,idx[~held])]
  return cache[name,s]

 for seed in [42,43,44]:
  g,t=features('Gap',seed),features('A2',seed)
  ar,ap,rA=decompose(g,t)
  gr,gp,rG=decompose(t,g)
  diagnostics.append([f,seed,rA,rG])
  for k,parts in enumerate([(g,t),(g,ar),(gr,t),(gr,ar),(gr,ar,gp,ap)]):
   def mix(x,i):
    return unit(np.concatenate([x]+[.5/np.sqrt(len(parts))*v[i] for v in parts],1))
   _,z,_,anchor=space(mix(a,0),mix(b,1),u[held],w[held])
   ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
   assert np.isfinite(ans).all()
   if k==0:
    err=np.max(abs(ans-np.load(f'fusion67/R4_{seed}_{f}.npy')))
    print('replay',err,flush=True)
    assert err<1e-6
   np.save(out/f'D{k}_{seed}_{f}.npy',ans)
  print(f,seed,flush=True)
keys=['FAR','FRR','HTER','EER','AUC','FRR@5']
def margin(s):
 return s-np.stack([np.delete(s,j,axis=2).max(2) for j in range(10)],2)
flags={}
def score(s):
 flags[arm,seed]=[]
 def calc(ids,sel,cc):
  mask=U[cc,None]!=USERS
  tau=np.array([np.nextafter(np.quantile(b[mask],.95,method='higher'),np.inf) for b in s[:,np.searchsorted(ev,cc)]])
  z=s[sel,np.searchsorted(ev,ids)]-tau[sel,None]
  if len(ids)==427 and sel[0]!=np.searchsorted(words,W[test[0]])+1:
   flags[arm,seed].append(z>=0)
  rows=[]
  for j in range(10):
   y=U[ids]==j+1
   m=independent_metrics(y,z[:,j],0)
   neg=np.sort(z[~y,j])[::-1]
   rows.append([100*m[k] for k in keys[:5]]+[100*np.mean(z[y,j]<=neg[int(.05*len(neg))])])
  return np.array(rows)
 covered,*other=[calc(test,(np.searchsorted(words,W[test])+r)%11+1,cal) for r in range(11)]
 cross=np.mean(other,0)
 return np.stack([covered,cross,cross-covered,calc(q,np.zeros(len(q),int),cal),np.mean([calc(b,np.zeros(len(b),int),a) for _,a,b in trials[1:]],0)])
data={};report=dict(metrics=keys,conditions=['covered','cross','gap','history','development'],arms={},comparisons={})
for arm in ['D'+str(k) for k in range(5)]:
 values=[]
 for seed in (42,43,44):
  values.append(score(margin(np.mean([np.load(out/f'{arm}_{seed}_{f}.npy') for f in range(3)],0))))
 r=np.stack(values)
 assert r.shape==(3,5,10,6)
 data[arm]=r
 report['arms'][arm]=dict(mean=r.mean((0,2)).tolist(),user=r.mean(0).tolist(),seed=r.mean(2).tolist())
 print(arm,r.mean((0,2)).round(4),flush=True)
ix=np.random.default_rng(64).integers(0,10,(10000,10))
truth=U[test,None]==USERS
report['errors']={}
for a,b in [('D'+str(k),'D0') for k in range(5)]:
 def bad(k):return np.stack([flags[k,i] for i in (42,43,44)])!=truth
 x1,x2=bad(a),bad(b)
 assert x1.shape==(3,10,427,10)
 report['errors'][a+'-'+b]=[[float(v[:,:,ms].sum(2).mean()) for v in [x1&~x2,x2&~x1,x1&x2]] for ms in [truth,~truth]]
 d=data[a]-data[b]
 y=d.mean(0)
 ci=np.quantile(y[:,ix].mean(2),[.025,.975],axis=1)
 report['comparisons'][a+'-'+b]=dict(lo=ci[0].tolist(),hi=ci[1].tolist(),joint_seeds=int(((d.mean(2)[:,1,:2]<0).all(1)&(d.mean(2)[:,2,3]<0)).sum()))

report['held_r2']=diagnostics
(out/'result.json').write_text(json.dumps(report,allow_nan=False))
