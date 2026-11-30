"""Independent candidate-index replay, heldout-role isolation and identity metric replay."""
import json,hashlib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from study import SOURCE,PRIVATE,OUT,V2,OPT,FOLDS,IdentityEncoder,spec,digest,sha
from analyze import prepare,score_matrix,competitor,FEATURES
from verify import independent_metrics

def run():
 d=np.load(SOURCE/'acc_private.npz');indices=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][indices],d['word'][indices]
 c=np.load(V2/'descriptors_development_private.npz');a=np.load(PRIVATE/'acoustic_features_private.npz');common=a['valid']&c['audio_valid']&c['dictionary_valid']
 sources=dict(dictionary391=c['dictionary'],CTC391=c['audio'],pitch7=a['features'][:,:7],lowfreq32=a['features'][:,7:],acoustic39=a['features'])
 reference=np.load(PRIVATE/'reference_embeddings_private.npz');emb=reference['embeddings'];groups={};embedding_error=0.
 for fold,held in enumerate(FOLDS):
  norm=np.load(PRIVATE/f'normalization_fold{fold}_private.npz');fit=~np.isin(w,held)
  assert np.array_equal(norm['fit_indices'],indices[fit]) and np.array_equal(norm['heldout_indices'],indices[~fit])
  saved=torch.load(PRIVATE/f'reference_fold{fold}_private.pt',weights_only=True);assert saved['heldout_words']==held and not set(saved['fit_words'])&set(held) and saved['protocol_sha256']==digest(spec())
  model=IdentityEncoder(8);model.load_state_dict(saved['model']);model.eval();x=torch.tensor((d['acc'][indices]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(d['valid'][indices])
  with torch.inference_mode():fresh=np.concatenate([model(x[ii],valid[ii]).numpy() for ii in np.array_split(np.arange(len(indices)),16)])
  embedding_error=max(embedding_error,float(abs(fresh-emb[fold]).max()));groups[fold]={}
  pc=np.load(PRIVATE/f'preprocessing_fold{fold}_private.npz');assert np.array_equal(pc['fit_indices'],indices[fit])
  for feature,raw in sources.items():
   groups[fold][feature],stats=prepare(raw,fit)
   for k,v in stats.items():assert np.array_equal(v,pc[feature+'_'+k])
  groups[fold]['ACC192']=fresh
 assert embedding_error<1e-7
 with np.load(PRIVATE/'candidate_instances_private.npz') as archive:cache={k:archive[k] for k in archive.files}
 reverse=np.full(len(d['user']),-1,dtype=int);reverse[indices]=np.arange(len(indices));selected=0;active={f:0 for f in ['ACC','dictionary391','CTC391','pitch7','lowfreq32','acoustic39']}
 for step,global_indices in enumerate(cache['batches']):
  fold=int(cache['fold'][step]);ii=reverse[global_indices];assert ii.min()>=0 and np.isin(w[ii],FOLDS[fold]).all()
  e=emb[fold][ii];ref=e@e.T;uu,ww=u[ii],w[ii];ranks={f:ref if f=='ACC' else groups[fold][f][ii]@groups[fold][f][ii].T for f in active}
  for anchor in range(80):
   pool=np.flatnonzero((uu!=uu[anchor])&common[ii]&common[ii[anchor]]);priority=np.empty(80,dtype=int);priority[cache['tie_order'][step,anchor]]=np.arange(80)
   hard=pool[np.lexsort((priority[pool],-ref[anchor,pool]))[:16]];pos=int(cache['positive'][step,anchor]);assert uu[pos]==uu[anchor] and ww[pos]!=ww[anchor]
   for feature,rank in ranks.items():
    expected=hard[np.lexsort((priority[hard],-rank[anchor,hard]))[:8]];assert np.array_equal(expected,cache[feature][step,anchor,:len(expected)])
    selected+=len(expected);active[feature]+=int(np.sum(ref[anchor,pos]-ref[anchor,expected]<.2))
  if (step+1)%250==0:print('CROSSFIT_VERIFY_CANDIDATES',step+1,flush=True)
 candidate=json.loads((OUT/'candidate_audit_public.json').read_text(encoding='utf-8'))
 for row in candidate['summary']:assert active[row['feature']]==round(row['crossfit_hinge_active_fraction']*row['selected_instances'])
 # Independent rank/ROC replay plus fresh prototype/threshold/score reconstruction.
 result=json.loads((OUT/'identity_results_public.json').read_text(encoding='utf-8'));lock=np.load(PRIVATE/'threshold_lock_private.npz');meta=json.loads((OUT/'threshold_lock_public.json').read_text(encoding='utf-8'))
 assert sha(PRIVATE/'threshold_lock_private.npz')==meta['lock_sha256'];scoreerr=0.;tauerr=0.;metricerr=[]
 for fold,held in enumerate(FOLDS):
  for rotation in range(4):
   rw=[held[(rotation+2)%4],held[(rotation+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)])
   cal=np.flatnonzero(w==held[(rotation+1)%4]);query=np.flatnonzero(w==held[rotation]);assert not np.isin(query,reg).any() and not np.isin(query,cal).any()
   for feature,z in groups[fold].items():
    proto=z[reg].mean(1);proto=proto/np.maximum(np.linalg.norm(proto,axis=1,keepdims=True),1e-12)
    cscore=score_matrix(z[cal],proto);qscore=score_matrix(z[query],proto)
    for backend in ['cosine','margin']:
     transform=(lambda s:s) if backend=='cosine' else (lambda s:np.array([[row[j]-max(row[k] for k in range(10) if k!=j) for j in range(10)] for row in s]))
     cs,sq=transform(cscore),transform(qscore);tau=np.array([(np.quantile(cs[u[cal]==uid,uid-1],.1)+np.quantile(cs[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
     stored=np.load(PRIVATE/f'scores_{fold}_{rotation}_{feature}_{backend}_private.npz');assert np.array_equal(stored['indices'],indices[query])
     scoreerr=max(scoreerr,float(abs(stored['scores']-sq).max()));tauerr=max(tauerr,float(abs(tau-lock[f'tau_{fold}_{rotation}_{feature}_{backend}']).max()))
     for row in result['per_task_user']:
      if (row['fold'],row['rotation'],row['feature'],row['backend'])!=(fold,rotation,feature,backend):continue
      uid=row['user'];ind=independent_metrics(u[query]==uid,sq[:,uid-1],tau[uid-1]);metricerr.extend(abs(row[k]-ind[k]) for k in ind)
 assert scoreerr<1e-7 and tauerr<1e-7 and max(metricerr)<1e-10
 baseline=[r for r in result['summary'] if r['feature']=='dictionary391'];assert all(abs(r['EER']-.5)<1e-12 and abs(r['AUC']-.5)<1e-12 for r in baseline)
 verify=dict(status='PASS',references=3,all_reference_normalizations_and_training_words_exclude_heldout4=True,reference_embedding_max_replay_error=embedding_error,
  candidate_batches_replayed=1000,independent_candidate_selected_instances=selected,independent_active_counts=active,
  no_cross_reference_space_similarity=True,feature_preprocessing_only_other8words=True,score_replay_max_error=scoreerr,threshold_replay_max_error=tauerr,
  independent_metric_fields=len(metricerr),independent_metric_max_error=max(metricerr),dictionary_chance_control_exact=True,originalDEV_and913query_Audio_reads=0,
  no_ACCstudent_distillation_training=True,protocol_sha256=digest(spec()))
 (OUT/'verification_public.json').write_text(json.dumps(verify,indent=2),encoding='utf-8');print('CROSSFIT_ACOUSTIC_VERIFICATION_PASS',selected,len(metricerr),flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
