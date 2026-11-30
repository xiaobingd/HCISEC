import argparse,json,hashlib
import numpy as np
from context import ROOT,SOURCE,PRIVATE,OUT,CACHE,AUDIT,DESCRIPTOR,OPT,FOLDS,ARMS,lock,sha,digest
from objective import choose,relation_scores

def inputs():
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit]
 a=np.load(CACHE/'acoustic_features_private.npz');c=np.load(DESCRIPTOR);assert np.array_equal(a['indices'],fit) and np.array_equal(c['indices'],fit)
 av=a['valid'];cv=c['audio_valid'];raw=a['features'];ctc=c['audio'];ref=np.load(CACHE/'reference_embeddings_private.npz');assert np.array_equal(ref['indices'],fit)
 z={};cz={}
 for f in range(3):
  p=np.load(CACHE/f'preprocessing_fold{f}_private.npz');expected=fit[~np.isin(w,FOLDS[f])];assert np.array_equal(p['fit_indices'],expected)
  zz=(np.where(np.isfinite(raw),raw,p['acoustic39_median'])-p['acoustic39_mean'])/p['acoustic39_std'];z[f]=zz/np.maximum(np.linalg.norm(zz,axis=1,keepdims=True),1e-12)
  cc=(ctc-p['CTC391_mean'])/p['CTC391_std'];cz[f]=cc/np.maximum(np.linalg.norm(cc,axis=1,keepdims=True),1e-12)
 return d,fit,u,w,av,cv,ref['embeddings'],z,cz

def prepare(seed):
 spec=lock();assert json.loads((AUDIT/'verification_public.json').read_text())['status']=='PASS'
 d,fit,u,w,av,cv,ref,z,cz=inputs();rng=np.random.default_rng(seed+19000);tr=np.random.default_rng(seed+19600);pr=np.random.default_rng(seed+19400)
 perm=pr.permutation(10)
 while np.any(perm==np.arange(10)):perm=pr.permutation(10)
 donor=np.empty(len(fit),dtype='int64');reuse=0
 for uid in range(1,11):
  for word in OPT:
   a=np.flatnonzero((u==uid)&(w==word));b=np.flatnonzero((u==perm[uid-1]+1)&(w==word));assert len(b)>0
   a=a[np.argsort(d['ordinal'][fit[a]],kind='stable')];b=b[np.argsort(d['ordinal'][fit[b]],kind='stable')];donor[a]=b[np.arange(len(a))%len(b)];reuse+=max(0,len(a)-len(b))
 assert np.all(w[donor]==w) and np.all(u[donor]!=u) and np.all(u[donor]==perm[u-1]+1)
 batches=[];supports=[];queries=[];ties=[];tops=[];sels={a:[] for a in ARMS[1:]};priorities={a:[] for a in ARMS[1:]};reference_margin=[];coverage=np.zeros(10,dtype=int)
 teacher_positive={a:0 for a in ARMS[2:]};teacher_valid={a:0 for a in ARMS[2:]}
 for step in range(1000):
  f=step%3;order=rng.permutation(FOLDS[f]);ii=np.array([j for uid in range(1,11) for word in order for j in rng.choice(np.flatnonzero((u==uid)&(w==word)),2,replace=False)],dtype='int64')
  support=np.arange(80).reshape(10,8)[:,:4];query=np.arange(80).reshape(10,8)[:,4:].reshape(-1);labels=u[ii[query]]-1;tie=np.stack([tr.permutation(10) for _ in query]);rr=relation_scores(ref[f][ii],support,query)
  assert set(w[ii[support]].ravel()).isdisjoint(w[ii[query]])
  top,selected,priority=choose(rr,labels,tie);tops.append(top);sels['C1'].append(selected);priorities['C1'].append(priority)
  reference_margin.append(rr[np.arange(40),labels,None]-np.take_along_axis(rr,top,axis=1))
  for arm,zz,vv in [('C2',cz[f],cv),('C3',z[f],av),('C4',z[f][donor],av[donor])]:
   aa=relation_scores(zz[ii],support,query);pv=vv[ii[support]].all(1);ok=vv[ii[query],None]&pv[None,:]
   _,selected,priority=choose(rr,labels,tie,aa,ok);sels[arm].append(selected);priorities[arm].append(priority)
   da=aa[np.arange(40),labels,None]-np.take_along_axis(aa,top,axis=1);eligible=np.take_along_axis(ok,top,axis=1)&ok[np.arange(40),labels,None]
   teacher_positive[arm]+=int(((da>0)&eligible).sum());teacher_valid[arm]+=int(eligible.sum())
   if arm=='C3':coverage+=np.bincount(labels[eligible.any(1)],minlength=10)
  batches.append(fit[ii]);supports.append(support);queries.append(query);ties.append(tie)
 sels={k:np.stack(v) for k,v in sels.items()};priorities={k:np.stack(v) for k,v in priorities.items()};overlap={}
 for a in ['C1','C2','C4']:overlap[a]=float((sels['C3'][...,None]==sels[a][...,None,:]).any(-1).mean())
 reasons=[]
 if not np.all(coverage>0):reasons.append('missing_user_candidate')
 if not priorities['C3'].any():reasons.append('no_C3_priority')
 if overlap['C2']>=.95 or overlap['C4']>=.95:reasons.append('teacher_selection_not_distinct')
 target=PRIVATE/f'episodes_{seed}_private.npz';np.savez_compressed(target,batches=np.stack(batches),support=np.stack(supports),query=np.stack(queries),tie=np.stack(ties),top3=np.stack(tops),donor=donor,identity_permutation=perm,**{k+'_selected':v for k,v in sels.items()},**{k+'_priority':v for k,v in priorities.items()})
 public=dict(status='PASS' if not reasons else 'STOP',seed=seed,protocol_sha256=digest(spec),episodes_sha256=sha(target),tasks=1000,fold_tasks=[334,333,333],fixed_negatives_per_query=2,teacher_valid_user_candidate_counts=coverage.tolist(),C3_top2_overlap=overlap,
  priority_fraction={k:float(v.mean()) for k,v in priorities.items()},fallback_fraction={k:float(1-v.mean()) for k,v in priorities.items()},teacher_positive_fraction={k:teacher_positive[k]/max(1,teacher_valid[k]) for k in teacher_positive},reference_top3_margin_violation_fraction=float((np.stack(reference_margin)<.2).mean()),
  permutation=dict(global_derangement=True,sameword=True,recording_ordinal_rank_matching=True,cyclic_reuses=reuse,donor_valid_fraction=float(av[donor].mean()),source_valid_fraction=float(av.mean()),private_mapping_public=False),
  reference_checkpoint_sha256=[sha(CACHE/f'reference_fold{f}_private.pt') for f in range(3)],reference_normalization_sha256=[sha(CACHE/f'normalization_fold{f}_private.npz') for f in range(3)],stop_reasons=reasons,formal_query_scores_read=0,query_Audio_reads=0)
 (OUT/f'candidate_audit_seed{seed}_public.json').write_text(json.dumps(public,indent=2),encoding='utf-8')
 if seed==42:(OUT/'candidate_audit_public.json').write_text(json.dumps(public,indent=2),encoding='utf-8')
 print(json.dumps(public),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);prepare(p.parse_args().seed)
