import itertools
import numpy as np

def paired(rows,feature_key,reference,controls,metrics,backend=None):
 rng=np.random.default_rng(261130);draw=rng.integers(0,10,(10000,10));signs=np.array(list(itertools.product([-1,1],repeat=10)));out=[]
 for metric in metrics:
  group=[]
  for control in controls:
   differences=[]
   for uid in range(1,11):
    def mean(arm):return np.mean([r[metric] for r in rows if r[feature_key]==arm and r['user']==uid and (backend is None or r['backend']==backend)])
    differences.append(float(mean(reference)-mean(control)))
   d=np.array(differences);ci=np.quantile(d[draw].mean(1),[.025,.975]);p=float(np.mean(abs((signs*d).mean(1))>=abs(d.mean())-1e-12))
   group.append(dict(comparison=reference+'-'+control,metric=metric,difference=float(d.mean()),user_cluster95CI=ci.tolist(),exact_signflip_p=p,per_user_difference=[dict(user=i+1,difference=float(v)) for i,v in enumerate(d)],users=10))
  last=0
  for rank,idx in enumerate(np.argsort([r['exact_signflip_p'] for r in group])):
   last=max(last,(len(group)-rank)*group[int(idx)]['exact_signflip_p']);group[int(idx)]['Holm_within_metric_p']=min(1.,last)
  out+=group
 return out
