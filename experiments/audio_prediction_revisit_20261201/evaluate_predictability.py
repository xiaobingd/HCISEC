from context import SEED
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from context import SOURCE,PRIVATE,OUT,CACHE,FOLDS,ARMS,protocol,digest,sha
from objective import Predictor
from statistics import paired

def regression_metrics(pred,truth):
 result={}
 for suffix,sl in [('',slice(None)),('_pitch7',slice(0,7)),('_lowfreq32',slice(7,None))]:
  p,t=pred[:,sl],truth[:,sl];m=float(np.mean((p-t)**2));result.update({'MSE'+suffix:m,'MAE'+suffix:float(np.mean(abs(p-t))),'R2'+suffix:float(1-m/max(float(np.mean(t**2)),1e-12))})
 return result

def run():
 d=np.load(SOURCE/'acc_private.npz');ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings'];rows=[];residual=[];identity=[]
 for fold,held in enumerate(FOLDS):
  with np.load(PRIVATE/f'targets_fold{fold}_private.npz') as f:c={k:f[k] for k in f.files}
  ii=c['indices'];u,w=d['user'][ii],d['word'][ii];target=c['target'].astype('float64');train=np.isin(ii,c['train_indices']);good=c['valid'];norm=np.load(CACHE/f'normalization_fold{fold}_private.npz')
  x=torch.tensor((d['acc'][ii]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vm=torch.tensor(d['valid'][ii]);preds={'P0':np.zeros_like(target),'P1':np.stack([target[c['mask']&(u==uid)].mean(0) for uid in u])}
  hashes={}
  for arm in ARMS:
   p=PRIVATE/f'predictor_fold{fold}_{arm}_private.pt';s=torch.load(p,weights_only=True);assert s['protocol_sha256']==digest(protocol()) and s['steps']==500;model=Predictor(arm);model.load_state_dict(s['model']);model.eval()
   with torch.inference_mode():pred=np.concatenate([model(torch.tensor(ref[fold][jj])).numpy() if arm=='P2' else model(x[jj],vm[jj]).numpy() for jj in np.array_split(np.arange(len(ii)),16)])
   preds[arm]=pred.astype('float64');hashes[arm]=sha(p)
  np.savez_compressed(PRIVATE/f'predictions_fold{fold}_private.npz',indices=ii,**preds)
  for arm,pred in preds.items():
   for uid in range(1,11):
    for word in held:
     jj=np.flatnonzero((u==uid)&(w==word)&good);assert len(jj)>0
     rows.append(dict(fold=fold,word=word,user=uid,arm=arm,valid_windows=len(jj),**regression_metrics(pred[jj],target[jj])))
     if len(jj)>1:
      # Offline leave-one-out means: heldout labels and targets are never used by the predictor.
      pr=pred[jj]-(pred[jj].sum(0)-pred[jj])/(len(jj)-1);tr=target[jj]-(target[jj].sum(0)-target[jj])/(len(jj)-1)
      den=np.linalg.norm(pr)*np.linalg.norm(tr);corr=float(np.sum(pr*tr)/den) if den>1e-12 else None
      residual.append(dict(fold=fold,word=word,user=uid,arm=arm,valid_windows=len(jj),residual_MSE=float(np.mean((pr-tr)**2)),zero_prediction_MSE=float(np.mean(tr**2)),residual_correlation=corr))
     wins=[]
     for q in jj:
      genuine=float(np.mean((pred[q]-target[q])**2));rates=[]
      for attacker in range(1,11):
       if attacker==uid:continue
       other=np.flatnonzero((u==attacker)&(w==word)&good);err=np.mean((pred[q]-target[other])**2,axis=1);rates.append(float(np.mean((genuine<err-1e-12)+.5*(abs(genuine-err)<=1e-12))))
      wins.append(np.mean(rates))
     identity.append(dict(fold=fold,word=word,user=uid,arm=arm,sameword_otheruser_pairwise_discrimination=float(np.mean(wins))))
 summary=[]
 for arm in ['P0','P1']+ARMS:
  rr=[r for r in rows if r['arm']==arm];res=[r for r in residual if r['arm']==arm];idt=[r for r in identity if r['arm']==arm];cor=[r['residual_correlation'] for r in res if r['residual_correlation'] is not None]
  summary.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in rr])) for k in ['MSE','MAE','R2','MSE_pitch7','MAE_pitch7','R2_pitch7','MSE_lowfreq32','MAE_lowfreq32','R2_lowfreq32']},residual_MSE=float(np.mean([r['residual_MSE'] for r in res])),residual_correlation=float(np.mean(cor)) if cor else None,residual_valid_user_word_cells=len(res),sameword_otheruser_pairwise_discrimination=float(np.mean([r['sameword_otheruser_pairwise_discrimination'] for r in idt]))))
 result=dict(status='COMPLETE_STAGE_A_PREDICTION',seed=SEED,word_folds=3,independent_training_seeds=1,trained_predictors=len(ARMS)*3,all_groups_scored_against_correct_heldout_targets=True,summary=summary,per_fold_word_user=rows,residual_per_fold_word_user=residual,identity_diagnostic_per_fold_word_user=identity,
  comparisons=paired(rows,'arm','P3',['P0','P1','P2','P4','P5'],['MSE','MAE']),aggregation='mean peruser word and fold,then macro;users are statistical units',P1_is_identity_label_oracle=True,query_Audio_reads=0,formal_query_scores_read=0)
 (OUT/'prediction_results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('PREDICTION_SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
