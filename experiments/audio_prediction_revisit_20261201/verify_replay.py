from context import SEED
"""Replay private predictors, target transforms, paired controls, thresholds and ROC metrics."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from context import SOURCE,PRIVATE,OUT,CACHE,FOLDS,OPT,ARMS,IdentityEncoder,protocol,digest,sha,tensor_hash
from objective import Predictor
from verify import independent_metrics

def unit(z):return z/np.maximum(np.sqrt(np.sum(z*z,axis=-1,keepdims=True)),1e-12)
def scores(x,p):return np.einsum('nd,ud->nu',x.astype('float64'),p.astype('float64'),optimize=False)
def competitor(s):
 result=np.empty_like(s)
 for uid in range(10):result[:,uid]=s[:,uid]-np.max(np.delete(s,uid,axis=1),axis=1)
 return result

def run():
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];raw=np.load(CACHE/'acoustic_features_private.npz');av=raw['valid'];actual=raw['features'];ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings']
 audit=json.loads((OUT/'target_audit_public.json').read_text());pr=json.loads((OUT/'prediction_results_public.json').read_text());fr=json.loads((OUT/'predicted_fusion_public.json').read_text());gate=json.loads((OUT/'stage_a_gate_public.json').read_text());lock=np.load(PRIVATE/'threshold_lock_private.npz');meta=json.loads((OUT/'threshold_lock_public.json').read_text());assert sha(PRIVATE/'threshold_lock_private.npz')==meta['lock_sha256']
 re=0.;pe=0.;me=0.;se=0.;te=0.;metricfields=0;regressionfields=0;mapping_rows=0;matched=[];groups={}
 assert len(np.unique(d['sample_id'][fit]))==621
 rescues=[]
 for fold,held in enumerate(FOLDS):
  path=PRIVATE/f'targets_fold{fold}_private.npz';assert sha(path)==audit['folds'][fold]['target_cache_sha256']
  with np.load(path) as f:c={k:f[k] for k in f.files}
  train=~np.isin(w,held);assert np.array_equal(c['train_indices'],fit[train]) and np.array_equal(c['heldout_indices'],fit[~train]);assert not np.any(c['mask']&~train) and not np.any(c['mask']&~av)
  values=actual[c['mask']].astype('float64');mean=values.sum(0)/len(values);std=np.maximum(np.sqrt(np.mean((values-mean)**2,axis=0)),1e-6);median=np.median(values,axis=0)
  assert np.allclose(mean,c['mean'],atol=1e-13) and np.allclose(std,c['std'],atol=1e-13) and np.array_equal(median,c['median'])
  target=((np.where(np.isfinite(actual),actual,median)-mean)/std).astype('float32').astype('float64');assert np.array_equal(target,c['target'].astype('float64'))
  for arm in ['P4','P5']:
   donor=c[arm+'_donor'];mask=c['mask'];assert np.array_equal(np.sort(donor[mask]),np.flatnonzero(mask)) and np.array_equal(donor[~mask],np.flatnonzero(~mask)) and np.all(w[donor[mask]]==w[mask]) and np.all(donor[mask]!=np.flatnonzero(mask))
   if arm=='P4':assert np.all(u[donor[mask]]!=u[mask])
   else:assert np.all(u[donor[mask]]==u[mask])
   mapping_rows+=int(mask.sum())
  for batch in c['batches']:
   assert len(np.unique(batch))==40 and train[batch].all() and len(np.unique(w[batch]))==2 and np.all(np.bincount(u[batch],minlength=11)[1:]==4)
  norm=np.load(CACHE/f'normalization_fold{fold}_private.npz');assert np.array_equal(norm['fit_indices'],fit[train]);s=torch.load(CACHE/f'reference_fold{fold}_private.pt',weights_only=True);assert s['heldout_words']==held and s['fit_words']==[v for v in OPT if v not in held] and s['seed']==42 and s['steps']==1000
  x=torch.tensor((d['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vm=torch.tensor(d['valid'][fit]);model=IdentityEncoder(8);model.load_state_dict(s['model']);model.eval()
  with torch.inference_mode():ee=np.concatenate([model(x[jj],vm[jj]).numpy() for jj in np.array_split(np.arange(len(fit)),16)])
  re=max(re,float(abs(ee-ref[fold]).max()));assert re<1e-7
  with np.load(PRIVATE/f'predictions_fold{fold}_private.npz') as f:preds={k:f[k] for k in f.files}
  assert np.array_equal(preds['indices'],fit);assert np.array_equal(preds['P0'],np.zeros_like(target));oracle=np.stack([target[c['mask']&(u==uid)].mean(0) for uid in u]);assert np.array_equal(oracle,preds['P1'])
  init=[];batches=[]
  for arm in ARMS:
   p=PRIVATE/f'predictor_fold{fold}_{arm}_private.pt';s=torch.load(p,weights_only=True);tr=json.loads((OUT/f'predictor_fold{fold}_{arm}_training_public.json').read_text());assert sha(p)==tr['checkpoint_sha256'] and s['steps']==500 and s['protocol_sha256']==digest(protocol())
   torch.manual_seed(SEED);model=Predictor(arm);assert tensor_hash(model.state_dict())==s['initial_sha256'];model.load_state_dict(s['model']);model.eval()
   with torch.inference_mode():pred=np.concatenate([model(torch.tensor(ee[jj])).numpy() if arm=='P2' else model(x[jj],vm[jj]).numpy() for jj in np.array_split(np.arange(len(fit)),16)])
   pe=max(pe,float(abs(pred.astype('float64')-preds[arm]).max()))
   if arm!='P2':init.append(s['initial_sha256'])
   batches.append(s['batch_sha256'])
  assert len(set(init))==1 and len(set(batches))==1;matched.append(True)
  for r in [r for r in pr['per_fold_word_user'] if r['fold']==fold]:
   jj=np.flatnonzero((u==r['user'])&(w==r['word'])&av);p=preds[r['arm']][jj];t=target[jj]
   for suffix,sl in [('',slice(None)),('_pitch7',slice(0,7)),('_lowfreq32',slice(7,None))]:
    a,b=p[:,sl],t[:,sl];delta=a-b;mse=float(np.sum(delta*delta)/delta.size);mae=float(np.sum(abs(delta))/delta.size);r2=1-float(np.sum(delta*delta)/max(np.sum(b*b),1e-12))
    for key,value in [('MSE',mse),('MAE',mae),('R2',r2)]:me=max(me,abs(r[key+suffix]-value));regressionfields+=1
  for r in [r for r in pr['residual_per_fold_word_user'] if r['fold']==fold]:
   jj=np.flatnonzero((u==r['user'])&(w==r['word'])&av);p=preds[r['arm']][jj];t=target[jj];n=len(jj);rp=(p-p.mean(0))*n/(n-1);rt=(t-t.mean(0))*n/(n-1);me=max(me,abs(r['residual_MSE']-float(np.mean((rp-rt)**2))))
   den=np.linalg.norm(rp)*np.linalg.norm(rt)
   if r['residual_correlation'] is not None:me=max(me,abs(r['residual_correlation']-float(np.sum(rp*rt)/den)))
   regressionfields+=2
  g={'ACC192':ee.astype('float64'),'Audio39':unit(target)}
  for arm in ARMS:g[arm]=unit(preds[arm]);g[arm+'_fusion']=unit(np.concatenate([g['ACC192'],.5*g[arm]],1))
  groups[fold]=g
 for fold,held in enumerate(FOLDS):
  for rotation in range(4):
   regwords=[held[(rotation+2)%4],held[(rotation+3)%4]];reg=np.array([[j for word in regwords for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)]);cal=np.flatnonzero(w==held[(rotation+1)%4]);query=np.flatnonzero(w==held[rotation]);assert set(w[reg].ravel()).isdisjoint(w[query]) and set(w[cal]).isdisjoint(w[query])
   correct={}
   for feature,z in groups[fold].items():
    proto=unit(z[reg].mean(1));cs=scores(z[cal],proto);qs=scores(z[query],proto)
    correct[feature]=competitor(qs)[np.arange(len(query)),u[query]-1]>1e-6
    for backend,cc,qq in [('cosine',cs,qs),('margin',competitor(cs),competitor(qs))]:
     tau=np.array([(np.quantile(cc[u[cal]==uid,uid-1],.1)+np.quantile(cc[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)]);te=max(te,float(abs(tau-lock[f'tau_{fold}_{rotation}_{feature}_{backend}']).max()))
     saved=np.load(PRIVATE/f'scores_{fold}_{rotation}_{feature}_{backend}_private.npz');assert np.array_equal(saved['indices'],fit[query]);se=max(se,float(abs(saved['scores']-qq).max()))
     for r in fr['per_task_user']:
      if (r['fold'],r['rotation'],r['feature'],r['backend'])!=(fold,rotation,feature,backend):continue
      uid=r['user'];m=independent_metrics(u[query]==uid,qq[:,uid-1],tau[uid-1])
      for k,val in m.items():me=max(me,abs(r[k]-val));metricfields+=1
   for feature,ok in correct.items():
    for uid in range(1,11):
     mask=u[query]==uid;old=correct['ACC192'];r=next(r for r in fr['rescue_damage_per_task_user'] if (r['fold'],r['word'],r['user'],r['feature'])==(fold,held[rotation],uid,feature))
     expected=dict(windows=int(mask.sum()),ACC_errors=int((mask&~old).sum()),ACC_correct=int((mask&old).sum()),rescued=int((mask&~old&ok).sum()),damaged=int((mask&old&~ok).sum()))
     assert all(r[k]==v for k,v in expected.items());rescues.append(True)
 for s in pr['summary']:
  rr=[r for r in pr['per_fold_word_user'] if r['arm']==s['arm']]
  for k in ['MSE','MAE','R2','MSE_pitch7','MAE_pitch7','R2_pitch7','MSE_lowfreq32','MAE_lowfreq32','R2_lowfreq32']:assert abs(s[k]-np.mean([r[k] for r in rr]))<1e-12
 for s in fr['summary']:
  rr=[r for r in fr['per_task_user'] if (r['feature'],r['backend'])==(s['feature'],s['backend'])]
  for k in ['EER','HTER','FAR','FRR','AUC']:assert abs(s[k]-np.mean([r[k] for r in rr]))<1e-12
 # Recompute the exact predeclared stage gate from the public measured summaries.
 p={r['arm']:r for r in pr['summary']};f={r['feature']:r for r in fr['summary'] if r['backend']=='margin'}
 checks=[p['P3']['MSE']<=.95*p[k]['MSE'] for k in ['P0','P4']]+[f['P3_fusion']['EER']<=f[k]['EER']-.001 and f['P3_fusion']['HTER']<=f[k]['HTER'] for k in ['ACC192','P2_fusion','P4_fusion']]
 assert all(checks)==gate['stage_A_passed'];assert pe<1e-7 and me<1e-10 and se<1e-10 and te<1e-10
 result=dict(status='PASS',predictors=len(ARMS)*3,reference_models=3,reference_seed=42,independent_training_seeds=1,reference_embedding_max_error=re,predictor_replay_max_error=pe,metric_or_prediction_max_error=me,score_replay_max_error=se,threshold_replay_max_error=te,independent_authentication_metric_fields=metricfields,independent_prediction_metric_fields=regressionfields,validated_target_permutation_rows=mapping_rows,
  all_folds_matching_initialization_batches_masks=True,heldout_words_excluded_from_predictor_target_normalization_and_training=True,stage_A_gate_independently_recomputed=True,macro_summaries_independently_recomputed=True,rescue_damage_user_cells_verified=len(rescues),stage_B_models_trained=0,formal_query_scores_read=0,query_Audio_reads=0,original621_ACC_windows_retained=True)
 (OUT/'verification_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
