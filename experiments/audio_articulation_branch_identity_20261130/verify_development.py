"""Replay all developer scores/thresholds and verify frozen-base/matched-control invariants."""
import argparse,json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from study import PRIVATE,OUT,ARMS,Student,Complement,config,digest,sha,OPT,DEV,batch_indices
from train_candidate import inputs
from evaluate_development import embed
from evaluate import normalize
from train_development import tensor_hash
from audit_gradient import objective

def run(seed):
 result=json.loads((OUT/f'development_{seed}_results_public.json').read_text(encoding='utf-8'));meta=json.loads((OUT/f'development_{seed}_threshold_lock_public.json').read_text(encoding='utf-8'))
 assert sha(PRIVATE/f'development_{seed}_threshold_lock_private.npz')==meta['lock_sha256']
 lock=np.load(PRIVATE/f'development_{seed}_threshold_lock_private.npz');data,allowed,fit,xall,vall=inputs();dev=np.flatnonzero(~fit);x=xall[dev];valid=vall[dev]
 u=data['user'][allowed][dev];w=data['word'][allowed][dev]
 base_saved=torch.load(PRIVATE/f'base_{seed}_private.pt',weights_only=True);initial=[];batch=[];score_error=0.;threshold_error=0.;training_diagnostic=[]
 reverse=np.full(len(data['user']),-1,dtype=int);reverse[allowed]=np.arange(len(allowed));audit_batches=reverse[batch_indices(data['user'],data['word'],OPT,seed+5000,8)]
 assert result['protocol_sha256']==digest(config()) and result['formal913_query_scores_read']==0
 for arm in ['BASE']+ARMS:
  path=PRIVATE/(f'base_{seed}_private.pt' if arm=='BASE' else f'{seed}_{arm}_private.pt');saved=torch.load(path,weights_only=True);assert sha(path)==meta['checkpoint_sha256'][arm]
  base=Student(392,12)
  if arm=='BASE':base.load_state_dict(saved['model']);model=base
  else:
   model=Complement(base);model.load_state_dict(saved['model']);assert tensor_hash(model.base.state_dict())==tensor_hash(base_saved['model'])==saved['base_sha256']
   initial.append(saved['initial_sha256']);batch.append(saved['batch_sha256'])
  model.eval();z=embed(model,x,valid,np.arange(len(dev)),arm)
  if arm!='BASE':
   diagnostics=[]
   with torch.inference_mode():
    for ii in audit_batches:
     y=torch.tensor(data['user'][allowed[ii]]-1,dtype=torch.long);words=torch.tensor(data['word'][allowed[ii]],dtype=torch.long)
     fused,_,_,_,_,art=model(xall[ii],vall[ii],.5);fl,fm=objective(fused,y,words);sl,sm=objective(art,y,words)
     diagnostics.append(dict(fused_hinge_violation_fraction=float((fm<.2).float().mean()),standalone_hinge_violation_fraction=float((sm<.2).float().mean()),
      fused_identity_loss=float(fl),standalone_identity_loss=float(sl)))
   training_diagnostic.append(dict(arm=arm,fit_only_batches=8,mean={k:float(np.mean([r[k] for r in diagnostics])) for k in diagnostics[0]}))
  for fold in range(4):
   rw=[DEV[(fold+2)%4],DEV[(fold+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)])
   cal=np.flatnonzero(w==DEV[(fold+1)%4]);query=np.flatnonzero(w==DEV[fold]);proto=normalize(z[reg].mean(1));cs=z[cal]@proto.T;scores=z[query]@proto.T
   tau=np.array([(np.quantile(cs[u[cal]==uid,uid-1],.1)+np.quantile(cs[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
   stored=np.load(PRIVATE/f'devscores_{seed}_{arm}_{fold}_private.npz')
   score_error=max(score_error,float(abs(scores-stored['scores']).max()));threshold_error=max(threshold_error,float(abs(tau-lock[f'tau_{arm}_{fold}']).max()))
  print('VERIFIED_DEVELOPMENT',seed,arm,flush=True)
 assert len(set(initial))==1 and len(set(batch))==1 and score_error<1e-7 and threshold_error<1e-7
 assert result['independent_metric_max_absolute_error']<1e-10
 public=dict(status='PASS',seed=seed,models=7,developer_words=DEV,registration_K=4,developer_windows=197,
  identical_initialization_and_batches=True,all_bases_frozen=True,initial_fingerprint_format='concatenated model and temporary-art-head SHA256 pair',
  score_max_absolute_error=score_error,threshold_max_absolute_error=threshold_error,independent_metric_fields_checked=result['independent_metric_fields_checked'],
  independent_metric_max_absolute_error=result['independent_metric_max_absolute_error'],formal913_query_scores_read=0,training_only_identity_diagnostic=training_diagnostic)
 (OUT/f'development_{seed}_verification_public.json').write_text(json.dumps(public,indent=2),encoding='utf-8')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);a=p.parse_args();torch.set_num_threads(4)
 with threadpool_limits(limits=4):run(a.seed)
