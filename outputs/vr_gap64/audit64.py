"""Training-word audit; never load query scores."""
from core import *
out=Path('gap64');out.mkdir(exist_ok=True)
rng=np.random.default_rng(6401)
A=[];B=[]
for f,ws in enumerate(folds):
 held=np.isin(w,ws)
 r=unit(ref['embeddings'][f].astype(float))
 d=np.load(f't_42_{(f+1)%3}.npz')
 assert np.array_equal(d['indices'],idx)
 valid=d['mask'].astype(bool)
 t=d['target'].astype(float)
 assert np.isfinite(t[held&valid]).all()
 audio=[];templates=[];query=[]
 for l in ws:
  cells=[np.flatnonzero((w==l)&(u==i)) for i in USERS]
  assert min(map(len,cells))>=3
  templates.append(unit(np.array([r[j[:2]].mean(0) for j in cells])))
  query.append([r[j[2:]] for j in cells])
  audio.append([t[j[valid[j]]].mean(0) for j in cells])
 def margin(i,j):
  vals=[]
  for k,z in enumerate(query[i]):
   s=z@templates[j].T
   vals.append((s[:,k]-np.delete(s,k,1).max(1)).mean())
  return np.array(vals)
 for i in range(4):
  for j in range(4):
   if i==j:continue
   v=(np.array(audio[i])-np.array(audio[j]))**2
   A.append(np.sqrt(.5*(v[:,:7].mean(1)+v[:,7:].mean(1))))
   B.append(margin(i,i)-margin(i,j))
def residual(x):
 z=rankdata(x,axis=1)
 return z-z.mean(1,keepdims=True)-z.mean(0,keepdims=True)+z.mean()
def test(a,b):
 x,y=residual(a),residual(b)
 scale=np.linalg.norm(x)*np.linalg.norm(y)
 rho=(x*y).sum()/scale
 null=np.array([(x[:,rng.permutation(10)]*y).sum()/scale for _ in range(9999)])
 return dict(rho=rho,p_positive=float((1+(null>=rho-1e-10).sum())/10000))
a,b=map(np.array,(A,B))
assert np.isfinite(a).all()
report=dict(overall=test(a,b),fold=[test(x,y) for x,y in zip(np.split(a,3),np.split(b,3))],mean_loss=float(b.mean()),users_mean_loss=b.mean(0).tolist())
print(report)
(out/'audit.json').write_text(json.dumps(report,allow_nan=False))
