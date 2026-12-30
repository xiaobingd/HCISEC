"""Post hoc only. Never use query features for fitting or threshold selection."""
from pathlib import Path
import numpy as np,json
U,W,O=[np.load(k+'.npy') for k in ('user','word','ordinal')]
users=np.arange(1,11)
reg=np.array([[[np.flatnonzero((U==i)&(W==j)&(O==o))[0] for o in (0,1)] for j in [20,21,22,35]] for i in users])
dev=np.flatnonzero(np.isin(W,[16,17,33,34]))
hist=np.flatnonzero(np.isin(W,[25,26,27,28,29,12,19,32,37,38,39]))
cal=np.flatnonzero(np.isin(W,[8,18,24,30,31,]))
ev=np.unique(np.r_[reg.ravel(),cal,hist,dev])
assert (len(hist),len(dev),len(cal),len(ev))==(647,197,233,1157)
def evaluate(arm,seed,b):
 x=np.mean([np.load(f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
 s=x-np.stack([np.delete(x,j,1).max(1) for j in range(10)],1)
 margin=np.zeros(len(b));rr=[]
 for word in ([None] if b is hist else np.unique(W[b])):
  a=cal if word is None else b[W[b]!=word]
  r=np.ones(len(b),bool) if word is None else W[b]==word
  tau=np.nextafter(np.quantile(s[np.searchsorted(ev,a)][U[a,None]!=users],.95,method='higher'),np.inf)
  margin[r]=s[np.searchsorted(ev,b[r]),U[b[r]]-1]-tau
  rr.append(np.mean([np.mean(margin[r&(U[b]==i)]<0) for i in users]))
 return margin,np.mean(rr)*100
def match(a,b,F,u,w,valid):
 # Equal person weight after averaging word-specific mean differences.
 v=[]; n=0;ct=[0,0];ids=[]
 for i in users:
  diffs=[]
  for j in np.unique(w):
   cell=(u==i)&(w==j)&valid
   x,y=a&cell,b&cell
   if not x.any() or not y.any():continue
   diffs.append(F[x].mean(0)-F[y].mean(0))
   ct[0]+=int(x.sum());ct[1]+=int(y.sum());n+=1
  if diffs:
   ids.append('U%02d'%i);v.append(np.mean(diffs,0))
 out=dict(users=len(v),cells=n,windows=ct)
 if len(v):
  v=np.array(v)
  out.update(delta=v.mean(0).tolist(),positive=(v>0).sum(0).tolist(),by_user=dict(zip(ids,v.tolist())))
  if len(v)>1:
   loo=(v.sum(0)-v)/(len(v)-1)
   out.update(min_loo=loo.min(0).tolist(),max_loo=loo.max(0).tolist())
 return out
res=dict(columns=['logF0_semitones','F0_IQR','period','voiced_fraction','level_dBFS','spectrum_variation','spectrum_distance','F0_distance','A1_margin'])
for name,b in [('history',hist),('development',dev)]:
 u,w=U[b],W[b]
 margins=[];rates=[]
 for arm in ['A1','A2','A3','A4']:
  rows=[evaluate(arm,s,b) for s in (42,43,44)]
  margins.append(np.array([x for x,y in rows]))
  rates.append(np.mean([y for x,y in rows]))
 m=np.array(margins); passed=m>=0
 rescue=~passed[0]&passed[1];new=passed[0]&~passed[1]
 r,z=passed[:2].sum(1)>=2
 groups={'rescue':~r&z,'persistent':~r&~z,'new':r&~z,'both_pass':r&z}
 t=np.load('robust62.npz')
 assert np.array_equal(t['idx'],np.union1d(hist,dev))
 f=t['Y'][np.searchsorted(t['idx'],b)].astype(float)
 valid=np.isfinite(f[:,:22]).all(1)
 F=np.c_[f[:,:6],np.zeros((len(f),2)),np.median(m[0],0)]
 for j in np.flatnonzero(valid):
  peers=(u==u[j])&(w==w[j])&valid
  peers[j]=False
  if not peers.any():F[j,6:8]=np.nan;continue
  diff=f[j]-np.median(f[peers],axis=0)
  F[j,6:8]=np.sqrt(np.mean(diff[6:22]**2)),abs(diff[0])
 good=np.isfinite(F).all(1)
 D=dict(frr=rates,valid=int(valid.sum()),usable=int(good.sum()),seed_rescue=rescue.sum(1).tolist(),seed_new=new.sum(1).tolist(),
  rescue_histogram=np.bincount(rescue.sum(0),minlength=4).tolist(),new_histogram=np.bincount(new.sum(0),minlength=4).tolist(),
  groups={k:int(v.sum()) for k,v in groups.items()},
  users={f'U{i:02d}':[int(((u==i)&v).sum()) for v in groups.values()] for i in users},
  controls={a:int((groups['rescue']&(passed[k].sum(0)>=2)).sum()) for k,a in [(2,'A3'),(3,'A4')]})
 for key,x,y in [('main','rescue','persistent'),('cost','new','both_pass'),('passed','rescue','both_pass')]:
  D[key]=match(groups[x],groups[y],F,u,w,good)
 D['any']=match(rescue.any(0),(~passed[0]&~passed[1]).any(0)&~rescue.any(0),F,u,w,good)
 D['strict']=match(rescue.sum(0)>=2,(~passed[0]&~passed[1]).sum(0)>=2,F,u,w,good)
 for key,cols in [('octave',[22,23]),('confident',[24])]:
  v=f[:,cols]
  D[key]=match(groups['rescue'],groups['persistent'],v,u,w,good&np.isfinite(v).all(1))
 D['A4rescue']=match(~r&(passed[3].sum(0)>=2),~r&(passed[3].sum(0)<2),F,u,w,good)
 D['A3rescue']=match(~r&(passed[2].sum(0)>=2),~r&(passed[2].sum(0)<2),F,u,w,good)
 D['specific']=match(groups['rescue']&(passed[3].sum(0)<2),groups['persistent']&(passed[3].sum(0)<2),F,u,w,good)
 res[name]=D
 print(name,rates,D['groups'],D['controls'],D['rescue_histogram'],D['main'].get('delta'))
Path('rescue62/summary.json').write_text(json.dumps(res,allow_nan=False))
