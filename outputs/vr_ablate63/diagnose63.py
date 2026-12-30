"""Post hoc paired diagnostics. ROC thresholds are never used for authentication."""
from core import *
folder=Path('ablate63')
labels=['locked_FAR','locked_FRR','FRR_at_FAR5','FRR_at_FAR3','FAR_at_FRR5','FRR_at_A1_FAR','top1_error','calibration_FAR_pooled','negative_threshold','hardest_impostor_pass','lower_rank_impostors_FAR','hardest_contribution_macro','others_contribution_macro','multi_pass','more_than_one_wrong_pass','rank2plus_true_pass','FRR_at_FAR5_minus_locked','actual_wrong_accepts','actual_false_rejects']
def rates(s,cal,qq,at=None):
 c=s[np.searchsorted(ev,cal)]
 imp=c[U[cal,None]!=USERS]
 tau=np.nextafter(np.quantile(imp,.95,method='higher'),np.inf)
 z=s[np.searchsorted(ev,qq)]
 y=U[qq,None]==USERS
 wp=y/y.sum(0)/10
 wn=(~y)/(~y).sum(0)/10
 far=wn[z>=tau].sum()
 frr=wp[z<tau].sum()
 if at is None:at=far
 order=np.argsort(-z.ravel(),kind='stable')
 end=np.r_[np.where(np.diff(z.ravel()[order]))[0],len(order)-1]
 fa=np.r_[0,np.cumsum(wn.ravel()[order])[end]]
 fr=1-np.r_[0,np.cumsum(wp.ravel()[order])[end]]
 def atfar(x):return fr[fa<=x+1e-10].min()
 hardest=np.where(y,-np.inf,z).max(1)
 hardest_hit=np.zeros_like(y)
 hardest_hit[np.arange(len(z)),np.where(y,-np.inf,z).argmax(1)]=True
 main=wn[hardest_hit&(z>=tau)].sum()
 v=[far,frr,atfar(.05),atfar(.03),fa[fr<=.05+1e-10].min(),atfar(at),np.mean(z[y]<0),np.mean(imp>=tau),float(tau<0),np.mean(hardest>=tau),((z>=tau)&~y).sum()/len(y)/9-np.mean(hardest>=tau)/9,main,far-main,np.mean((z>=tau).sum(1)>1),np.mean(((z>=tau)&~y).sum(1)>1),np.mean((z[y]<0)&(z[y]>=tau)),atfar(.05)-frr,((z>=tau)&~y).sum()/100,((z<tau)&y).sum()/100]
 return np.array(v)*100
byword={}
results={}
for seed in (42,43,44):
 for arm in ['A1','A2','F2','R4','F3','R2','F4','R1','F5','F6','R16']:
  paths=[(Path('.') if arm.startswith('A') else folder)/f'{arm}_{seed}_{f}.npy' for f in range(3)]
  if not all(p.exists() for p in paths):continue
  raw_scores=np.mean([np.load(p) for p in paths],0)
  s=raw_scores-np.stack([np.delete(raw_scores,j,1).max(1) for j in range(10)],1)
  if arm=='A1':targets=[rates(s,a,b)[0]/100 for _,a,b in trials]
  vs=np.array([rates(s,a,b,t) for (_,a,b),t in zip(trials,targets)])
  if arm in ['A1','A2','F2','R4']:
   byword.setdefault(arm,[]).append(vs[1:,[0,1,2,11,12,14,17,18]])
  results.setdefault(arm,[]).append([vs[0],vs[1:].mean(0)])
for k,v in byword.items():
 if len(v)==3:print("dev words",k,np.mean(v,0).round(3).tolist())
full=dict(dev_word_ids=dev,word_metrics=[labels[i] for i in [0,1,2,11,12,14,17,18]],dev_words={k:np.mean(v,0).tolist() for k,v in byword.items()},metrics=labels,order=['historical','development'],arms={})
for k,v in results.items():
 if len(v)!=3:continue
 m=np.mean(v,0)
 full['arms'][k]=dict(mean=m.tolist(),seeds=np.array(v).tolist())

if len(full['arms'])==11:(folder/'diagnostics.json').write_text(json.dumps(full,allow_nan=False))
