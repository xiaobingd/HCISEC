"""One predeclared closed-set score: target cosine minus strongest registered competitor."""
import json,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from study import SOURCE,PRIVATE,OUT,ARMS,Student,Complement,OPT,DEV,digest,sha
from train_candidate import inputs
from evaluate_development import embed,paired
from evaluate import normalize,metrics
from verify import independent_metrics

def competitor_margin(scores):
 s=np.asarray(scores);assert s.ndim==2 and s.shape[1]==10
 other=np.broadcast_to(s[:,None,:],(len(s),10,10)).copy();other[:,np.arange(10),np.arange(10)]=-np.inf
 return s-other.max(-1)

def run():
 spec=dict(status='LOCKED_BEFORE_TRANSFORMED_DEVELOPMENT_SCORES',method='targetCosine-maxCosineOfOther9RegisteredTemplates',
  coefficient=1.,models=['BASE']+ARMS,seed=42,development_words=DEV,registration_K=4,
  thresholds='same(genuineCalQ10+all9ImpostorCalQ95)/2,computed on margin scores',
  rationale='closedset competition may reduce absolute cosine shift;not an Audio-specific gain assumption',
  constraints='no tuning,no user filtering,no913query rescore,no queryAudio,no queryidentity labels in scoring',
  scope='closedset known10registered users;cannot claim open-set/unseen-attacker performance',
  current_candidate_gate='originalS1rawcosine gate unchanged and failed;this is a separate bounded score comparison,not a replacement gate')
 p=OUT/'cohort_score_protocol_public.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==spec
 else:p.write_text(json.dumps(spec,indent=2),encoding='utf-8')
 data,allowed,fit,xall,vall=inputs();dev=np.flatnonzero(~fit);x=xall[dev];valid=vall[dev];u=data['user'][allowed][dev];w=data['word'][allowed][dev]
 embeddings={};hashes={}
 for arm in ['BASE']+ARMS:
  base=Student(392,12);path=PRIVATE/('base_42_private.pt' if arm=='BASE' else f'42_{arm}_private.pt');saved=torch.load(path,weights_only=True)
  if arm=='BASE':base.load_state_dict(saved['model']);model=base
  else:model=Complement(base);model.load_state_dict(saved['model'])
  model.eval();embeddings[arm]=embed(model,x,valid,np.arange(len(dev)),arm);hashes[arm]=sha(path)
 private={};folds=[]
 for fold in range(4):
  rw=[DEV[(fold+2)%4],DEV[(fold+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)])
  cal=np.flatnonzero(w==DEV[(fold+1)%4]);query=np.flatnonzero(w==DEV[fold]);folds.append((cal,query))
  for arm,z in embeddings.items():
   proto=normalize(z[reg].mean(1));scores=competitor_margin(z[cal]@proto.T)
   tau=np.array([(np.quantile(scores[u[cal]==uid,uid-1],.1)+np.quantile(scores[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
   private[f'proto_{arm}_{fold}']=proto;private[f'tau_{arm}_{fold}']=tau
 lockpath=PRIVATE/'cohort_threshold_lock_private.npz';meta=OUT/'cohort_threshold_lock_public.json'
 if meta.exists():
  old=np.load(lockpath);m=json.loads(meta.read_text(encoding='utf-8'));assert m['checkpoint_sha256']==hashes
  for k,v in private.items():assert np.array_equal(old[k],v)
 else:
  np.savez_compressed(lockpath,**private);meta.write_text(json.dumps(dict(locked_unix=time.time(),threshold_count=280,models=7,checkpoint_sha256=hashes,
   lock_sha256=sha(lockpath),protocol_sha256=digest(spec),transformed_query_scores_computed_before_lock=0,formal913query_scores_read=0),indent=2),encoding='utf-8')
 rows=[];errors=[]
 for fold,(cal,query) in enumerate(folds):
  for arm,z in embeddings.items():
   cosine=z[query]@private[f'proto_{arm}_{fold}'].T;scores=competitor_margin(cosine);tau=private[f'tau_{arm}_{fold}']
   # Independent direct-loop transformation; excludes own template exactly, no labels.
   manual=np.empty_like(cosine)
   for i in range(len(cosine)):
    for j in range(10):manual[i,j]=cosine[i,j]-max(cosine[i,k] for k in range(10) if k!=j)
   assert np.array_equal(manual,scores)
   np.savez_compressed(PRIVATE/f'cohort_scores_{arm}_{fold}_private.npz',indices=allowed[dev][query],scores=scores)
   for uid in range(1,11):
    m=metrics(u[query]==uid,scores[:,uid-1],tau[uid-1]);ind=independent_metrics(u[query]==uid,manual[:,uid-1],tau[uid-1]);errors.extend(abs(m[k]-ind[k]) for k in ind)
    rows.append(dict(seed=42,arm=arm,fold=fold,word=DEV[fold],user=uid,**m))
 summary=[]
 for arm in ['BASE']+ARMS:
  rr=[r for r in rows if r['arm']==arm];summary.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC','TAR']}))
 assert max(errors)<1e-10
 result=dict(status='COMPLETE_DEVELOPMENT_ONLY',seed=42,summary=summary,per_fold_word_user=rows,comparisons=paired(rows,42),protocol_sha256=digest(spec),
  independent_transformation_replay=True,independent_metric_fields_checked=len(errors),independent_metric_max_absolute_error=max(errors),
  formal913_query_scores_read=0,scope=spec['scope'],no_query_labels_in_score_transform=True,
  original_training_continuation_gate_still_failed=True)
 (OUT/'cohort_score_results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print('COHORT_SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
