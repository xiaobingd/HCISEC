from pathlib import Path
import numpy as np,json
p=Path('fuse78')
d=json.loads((p/'controls.json').read_text())
ix=np.random.default_rng(78).integers(0,10,(10000,10))
stats={}
for key in ['history','cross','dev']:
 stats[key]={}
 for a,b in [(1,0),(2,0),(3,0),(4,0),(2,7),(4,5),(1,8),(3,9),(7,6),(5,6),(8,6),(9,6)]:
  x,y=[d[key][f'H{i}'] for i in [a,b]]
  u,s=[np.array(x[k])-np.array(y[k]) for k in ('user','seed')]
  ci=np.quantile(u[ix].mean(1),[.025,.975],axis=0)
  stats[key][f'H{a}-H{b}']=dict(delta=u.mean(0).tolist(),ci=ci.tolist(),users=(u<0).sum(0).tolist(),both_users=int((u[:,:2]<0).all(1).sum()),both_seeds=int((s[:,:2]<0).all(1).sum()))
(p/'paired.json').write_text(json.dumps(stats,allow_nan=False))
