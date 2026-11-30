"""Four held-out developer words only; all calibration locks precede any developer query scoring."""
import argparse,json,time,itertools
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from study import SOURCE,PRIVATE,OUT,ARMS,Student,Complement,OPT,DEV,config,digest,sha
from train_candidate import inputs
from evaluate import metrics,normalize
from verify import independent_metrics

def embed(model,x,valid,indices,arm,art_only=False):
 zz=[]
 with torch.inference_mode():
  for ii in np.array_split(indices,max(1,int(np.ceil(len(indices)/40)))):
   if arm=='BASE':z=model(x[ii],valid[ii],auxiliary=False)[0]
   else:
    fused,_,_,_,_,art=model(x[ii],valid[ii],.5);z=art if art_only else fused
   zz.append(z.numpy())
 return np.concatenate(zz)

def paired(rows,seed):
 rng=np.random.default_rng(261130);draw=rng.integers(0,10,(10000,10));signs=np.array(list(itertools.product([-1,1],repeat=10)));result=[]
 for metric in ['EER','HTER','FAR','FRR','AUC']:
  group=[]
  for control in ['BASE','F1','S0','S2']:
   delta=[]
   for uid in range(1,11):
    a=np.mean([r[metric] for r in rows if r['arm']=='S1' and r['user']==uid]);b=np.mean([r[metric] for r in rows if r['arm']==control and r['user']==uid]);delta.append(float(a-b))
   d=np.array(delta);p=float(np.mean(abs((signs*d).mean(1))>=abs(d.mean())-1e-12));ci=np.quantile(d[draw].mean(1),[.025,.975])
   group.append(dict(seed=seed,comparison='S1-'+control,metric=metric,difference=float(d.mean()),user_cluster_95CI=ci.tolist(),exact_signflip_p=p,users=10,
    per_user_difference=[dict(user=i+1,difference=v) for i,v in enumerate(delta)],bootstrap_replicates=10000,sign_assignments=1024))
  last=0.
  for rank,idx in enumerate(np.argsort([r['exact_signflip_p'] for r in group])):
   last=max(last,(4-rank)*group[int(idx)]['exact_signflip_p']);group[int(idx)]['Holm4_within_metric_p']=min(1.,last)
  result+=group
 return result

def run(seed):
 spec=config();data,allowed,fit,xall,vall=inputs();dev=np.flatnonzero(~fit);x=xall[dev];valid=vall[dev];u=data['user'][allowed][dev];w=data['word'][allowed][dev]
 assert len(dev)==197 and set(w)==set(DEV) and not np.isin(w,OPT).any()
 models={};hashes={};embeddings={};art_embeddings={};dim={}
 for arm in ['BASE']+ARMS:
  base=Student(392,12);path=PRIVATE/(f'base_{seed}_private.pt' if arm=='BASE' else f'{seed}_{arm}_private.pt');saved=torch.load(path,weights_only=True)
  assert saved['protocol_sha256']==digest(spec)
  if arm=='BASE':base.load_state_dict(saved['model']);model=base
  else:model=Complement(base);model.load_state_dict(saved['model'])
  model.eval();models[arm]=model;hashes[arm]=sha(path);embeddings[arm]=embed(model,x,valid,np.arange(len(dev)),arm)
  if arm!='BASE':art_embeddings[arm]=embed(model,x,valid,np.arange(len(dev)),arm,True)
  dim[arm]=embeddings[arm].shape[1]
 # Embeddings for calibration are computed, but no query authentication scores are computed until all28 folds/models locks exist.
 locks=[];private={};folds=[]
 for fold in range(4):
  rw=[DEV[(fold+2)%4],DEV[(fold+3)%4]]
  reg=np.array([[j for word in rw for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)])
  cal=np.flatnonzero(w==DEV[(fold+1)%4]);query=np.flatnonzero(w==DEV[fold])
  assert reg.shape==(10,4) and not np.isin(query,reg).any() and not np.isin(query,cal).any()
  folds.append((reg,cal,query))
  for arm,z in embeddings.items():
   proto=normalize(z[reg].mean(1));score=z[cal]@proto.T
   tau=np.array([(np.quantile(score[u[cal]==uid,uid-1],.1)+np.quantile(score[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
   private[f'proto_{arm}_{fold}']=proto;private[f'tau_{arm}_{fold}']=tau;locks.append(dict(arm=arm,fold=fold,threshold_count=10))
   if arm!='BASE':
    az=art_embeddings[arm];ap=normalize(az[reg].mean(1));ac=az[cal]@ap.T
    at=np.array([(np.quantile(ac[u[cal]==uid,uid-1],.1)+np.quantile(ac[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
    private[f'art_proto_{arm}_{fold}']=ap;private[f'art_tau_{arm}_{fold}']=at
 lockpath=PRIVATE/f'development_{seed}_threshold_lock_private.npz';lockmeta=OUT/f'development_{seed}_threshold_lock_public.json'
 if lockmeta.exists():
  old=np.load(lockpath);meta=json.loads(lockmeta.read_text(encoding='utf-8'));assert meta['checkpoint_sha256']==hashes
  for k,v in private.items():assert np.array_equal(old[k],v)
 else:
  np.savez_compressed(lockpath,**private);lockmeta.write_text(json.dumps(dict(seed=seed,locked_unix=time.time(),fold_model_locks=locks,threshold_count=520,fused_threshold_count=280,diagnostic_art_threshold_count=240,
   checkpoint_sha256=hashes,lock_sha256=sha(lockpath),development_query_scores_computed_before_lock=0,formal913_query_scores_read=0),indent=2),encoding='utf-8')
 rows=[];wordrows=[];errors=[];artrows=[]
 for fold,(reg,cal,query) in enumerate(folds):
  for arm,z in embeddings.items():
   score=z[query]@private[f'proto_{arm}_{fold}'].T;tau=private[f'tau_{arm}_{fold}']
   np.savez_compressed(PRIVATE/f'devscores_{seed}_{arm}_{fold}_private.npz',scores=score,indices=allowed[dev][query])
   for uid in range(1,11):
    m=metrics(u[query]==uid,score[:,uid-1],tau[uid-1]);im=independent_metrics(u[query]==uid,score[:,uid-1],tau[uid-1]);errors.extend(abs(m[k]-im[k]) for k in im)
    rows.append(dict(seed=seed,arm=arm,fold=fold,word=DEV[fold],user=uid,**m))
   if arm!='BASE':
    art=art_embeddings[arm];pr=private[f'art_proto_{arm}_{fold}'];s=art[query]@pr.T;art_tau=private[f'art_tau_{arm}_{fold}']
    for uid in range(1,11):
     am=metrics(u[query]==uid,s[:,uid-1],art_tau[uid-1]);ai=independent_metrics(u[query]==uid,s[:,uid-1],art_tau[uid-1]);errors.extend(abs(am[k]-ai[k]) for k in ai)
     artrows.append(dict(seed=seed,arm=arm,fold=fold,word=DEV[fold],user=uid,**am))
 summary=[]
 for arm in ['BASE']+ARMS:
  rr=[r for r in rows if r['arm']==arm];summary.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC','TAR']}))
 lookup={r['arm']:r for r in summary};checks=[]
 for control in ['BASE','F1','S0','S2']:
  for metric in ['EER','HTER']:checks.append(dict(control=control,metric=metric,improvement=lookup[control][metric]-lookup['S1'][metric],passed=lookup['S1'][metric]<=lookup[control][metric]-.001))
 gate=all(r['passed'] for r in checks)
 assert max(errors)<1e-10
 result=dict(status='COMPLETE_DEVELOPMENT_ONLY',seed=seed,protocol_sha256=digest(spec),fit_words=OPT,development_words=DEV,summary=summary,per_fold_word_user=rows,
  art_only_diagnostic=artrows,comparisons=paired(rows,seed),continuation_gate=dict(passed=gate,checks=checks),
  independent_metric_fields_checked=len(errors),independent_metric_max_absolute_error=max(errors),formal913_query_scores_read=0,
  interpretation='developer K4,not formalK12;historically used developer words;no formalquery selection')
 (OUT/f'development_{seed}_results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print('DEVELOPMENT_SUMMARY',json.dumps(summary),flush=True);print('CONTINUATION_GATE',gate,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);a=p.parse_args();torch.set_num_threads(4)
 with threadpool_limits(limits=4):run(a.seed)
