from context import SEED
import json,time
import numpy as np
from context import SOURCE,PRIVATE,OUT,CACHE,FOLDS,ARMS,sha
from evaluate import metrics
from verify import independent_metrics
from statistics import paired

FEATURES=['ACC192','Audio39']+ARMS+[a+'_fusion' for a in ARMS]
def normalize(z):return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
def score_matrix(z,p):return np.einsum('nd,ud->nu',np.asarray(z,dtype='float64'),np.asarray(p,dtype='float64'),optimize=False)
def margin(s):
 other=np.broadcast_to(s[:,None,:],(len(s),10,10)).copy();other[:,np.arange(10),np.arange(10)]=-np.inf;return s-other.max(-1)
def collect():
 d=np.load(SOURCE/'acc_private.npz');ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings'];groups={};tasks=[];payload={};hashes={}
 for fold,held in enumerate(FOLDS):
  c=np.load(PRIVATE/f'targets_fold{fold}_private.npz');p=np.load(PRIVATE/f'predictions_fold{fold}_private.npz');ii=c['indices'];u,w=d['user'][ii],d['word'][ii];assert np.array_equal(ii,p['indices']);e=ref[fold].astype('float64');g={'ACC192':e,'Audio39':normalize(c['target'].astype('float64'))}
  for arm in ARMS:g[arm]=normalize(p[arm].astype('float64'));g[arm+'_fusion']=normalize(np.concatenate([e,.5*g[arm]],axis=1))
  groups[fold]=g;hashes[str(fold)]=sha(PRIVATE/f'predictions_fold{fold}_private.npz')
  for rotation in range(4):
   rw=[held[(rotation+2)%4],held[(rotation+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)]);cal=np.flatnonzero(w==held[(rotation+1)%4]);query=np.flatnonzero(w==held[rotation]);assert reg.shape==(10,4) and not set(w[reg].ravel())&set(w[query]) and not set(w[cal])&set(w[query]);tasks.append((fold,rotation,reg,cal,query))
   for name,z in g.items():
    proto=normalize(z[reg].mean(1));calscore=score_matrix(z[cal],proto);payload[f'proto_{fold}_{rotation}_{name}']=proto
    for backend,scores in [('cosine',calscore),('margin',margin(calscore))]:payload[f'tau_{fold}_{rotation}_{name}_{backend}']=np.array([(np.quantile(scores[u[cal]==uid,uid-1],.1)+np.quantile(scores[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
 return d,ii,groups,tasks,payload,hashes

def run():
 d,ii,groups,tasks,payload,hashes=collect();u=d['user'][ii];path=PRIVATE/'threshold_lock_private.npz';meta=OUT/'threshold_lock_public.json'
 if meta.exists():
  old=np.load(path);m=json.loads(meta.read_text());assert m['prediction_sha256']==hashes
  for k,v in payload.items():assert np.array_equal(v,old[k])
 else:
  np.savez_compressed(path,**payload);meta.write_text(json.dumps(dict(locked_unix=time.time(),threshold_count=len(FEATURES)*12*20,features=FEATURES,tasks=12,prediction_sha256=hashes,lock_sha256=sha(path),authentication_query_scores_computed_before_lock=0,query_Audio_used_for_deployed_features=False,Audio39_offline_upper_reference_only=True),indent=2),encoding='utf-8')
 rows=[];errors=[];rescues=[]
 for fold,rotation,reg,cal,query in tasks:
  scores={}
  for name,z in groups[fold].items():
   raw=score_matrix(z[query],payload[f'proto_{fold}_{rotation}_{name}']);scores[name]=raw
   for backend,s in [('cosine',raw),('margin',margin(raw))]:
    tau=payload[f'tau_{fold}_{rotation}_{name}_{backend}'];np.savez_compressed(PRIVATE/f'scores_{fold}_{rotation}_{name}_{backend}_private.npz',scores=s,indices=ii[query])
    for uid in range(1,11):
     m=metrics(u[query]==uid,s[:,uid-1],tau[uid-1]);ind=independent_metrics(u[query]==uid,s[:,uid-1],tau[uid-1]);errors.extend(abs(m[k]-ind[k]) for k in ind);rows.append(dict(fold=fold,rotation=rotation,query_word=FOLDS[fold][rotation],user=uid,feature=name,backend=backend,**m))
  correct={name:margin(s)[np.arange(len(query)),u[query]-1]>1e-6 for name,s in scores.items()}
  for name,ok in correct.items():
   for uid in range(1,11):
    mask=u[query]==uid;old=correct['ACC192'];rescues.append(dict(fold=fold,word=FOLDS[fold][rotation],user=uid,feature=name,windows=int(mask.sum()),ACC_errors=int((mask&~old).sum()),ACC_correct=int((mask&old).sum()),rescued=int((mask&~old&ok).sum()),damaged=int((mask&old&~ok).sum())))
 assert max(errors)<1e-10
 summary=[]
 for backend in ['cosine','margin']:
  for name in FEATURES:
   rr=[r for r in rows if r['feature']==name and r['backend']==backend];summary.append(dict(feature=name,backend=backend,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC','TAR']}))
 result=dict(status='COMPLETE_STAGE_A_FUSION',summary=summary,per_task_user=rows,rescue_damage_per_task_user=rescues,comparisons=paired(rows,'feature','P3_fusion',['ACC192','P2_fusion','P4_fusion','P5_fusion'],['EER','HTER','FAR','FRR','AUC'],'margin'),all621_ACC_windows_retained=True,Audio39_offline_upper_reference_only=True,learned_prediction_features_use_only_ACC=True,fusion_gamma=.5,K=4,independent_metric_fields=len(errors),independent_metric_max_error=max(errors),formal_query_scores_read=0)
 (OUT/'predicted_fusion_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 pred=json.loads((OUT/'prediction_results_public.json').read_text());p={r['arm']:r for r in pred['summary']};f={r['feature']:r for r in summary if r['backend']=='margin'};checks=[]
 for c in ['P0','P4']:checks.append(dict(control=c,metric='prediction_MSE',required_relative_reduction=.05,relative_reduction=1-p['P3']['MSE']/p[c]['MSE'],passed=p['P3']['MSE']<=.95*p[c]['MSE']))
 for c in ['ACC192','P2_fusion','P4_fusion']:
  checks.append(dict(control=c,metric='EER',improvement=f[c]['EER']-f['P3_fusion']['EER'],passed=f['P3_fusion']['EER']<=f[c]['EER']-.001));checks.append(dict(control=c,metric='HTER',improvement=f[c]['HTER']-f['P3_fusion']['HTER'],passed=f['P3_fusion']['HTER']<=f[c]['HTER']))
 audit=json.loads((OUT/'target_audit_public.json').read_text());checks.append(dict(metric='all_users_valid_coverage_and_source_isolation',passed=audit['status']=='PASS' and all(min(r['eachuser_train_valid'])>0 and min(r['eachuser_heldout_valid'])>0 for r in audit['folds'])))
 gate=dict(stage_A_passed=all(c['passed'] for c in checks),checks=checks,stage_B_allowed=all(c['passed'] for c in checks),trained_stage_B_arms=[],formal_allowed=False,seed=SEED,word_folds_not_independent_seeds=True)
 (OUT/'stage_a_gate_public.json').write_text(json.dumps(gate,indent=2),encoding='utf-8');print('FUSION_SUMMARY',json.dumps([r for r in summary if r['backend']=='margin']),flush=True);print('STAGE_A_GATE',gate['stage_A_passed'],flush=True)

if __name__=='__main__':run()
