"""Cross-fit candidate feasibility and content-controlled Audio identity diagnostics."""
import json,itertools,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from study import ROOT,SOURCE,PRIVATE,OUT,V2,OPT,FOLDS,IdentityEncoder,lock,digest,sha
from objective import candidate_pool,select_negatives
from evaluate import normalize,metrics
from verify import independent_metrics
FEATURES=['dictionary391','CTC391','pitch7','lowfreq32','acoustic39','ACC192']

def score_matrix(z,proto):
 # Identical dictionary templates must yield exactly identical scores, even at SIMD block boundaries.
 return np.einsum('nd,ud->nu',np.asarray(z,dtype='float64'),np.asarray(proto,dtype='float64'),optimize=False)

def prepare(a,fit):
 median=np.nanmedian(a[fit],axis=0);median=np.where(np.isfinite(median),median,0);filled=np.where(np.isfinite(a),a,median)
 mean=filled[fit].mean(0);std=filled[fit].std(0);std=np.where(std>1e-6,std,1.)
 z=(filled-mean)/std;return normalize(z).astype('float32'),dict(median=median,mean=mean,std=std)

def competitor(s):
 other=np.broadcast_to(s[:,None,:],(len(s),10,10)).copy();other[:,np.arange(10),np.arange(10)]=-np.inf
 return s-other.max(-1)

def paired(rows):
 rng=np.random.default_rng(261130);draw=rng.integers(0,10,(10000,10));signs=np.array(list(itertools.product([-1,1],repeat=10)));result=[]
 pairs=[('acoustic39','CTC391'),('acoustic39','dictionary391'),('lowfreq32','CTC391'),('pitch7','CTC391')]
 for metric in ['EER','HTER','FAR','FRR','AUC']:
  group=[]
  for a,b in pairs:
   d=[]
   for uid in range(1,11):
    aa=np.mean([r[metric] for r in rows if r['feature']==a and r['user']==uid and r['backend']=='cosine']);bb=np.mean([r[metric] for r in rows if r['feature']==b and r['user']==uid and r['backend']=='cosine']);d.append(float(aa-bb))
   d=np.array(d);ci=np.quantile(d[draw].mean(1),[.025,.975]);p=float(np.mean(abs((signs*d).mean(1))>=abs(d.mean())-1e-12))
   group.append(dict(comparison=a+'-'+b,metric=metric,difference=float(d.mean()),user_cluster_95CI=ci.tolist(),exact_signflip_p=p,
    per_user_difference=[dict(user=i+1,difference=float(v)) for i,v in enumerate(d)],users=10,bootstrap_replicates=10000,sign_assignments=1024))
  last=0.
  for rank,idx in enumerate(np.argsort([r['exact_signflip_p'] for r in group])):
   last=max(last,(4-rank)*group[int(idx)]['exact_signflip_p']);group[int(idx)]['Holm4_within_metric_p']=min(1.,last)
  result+=group
 return result

def run():
 spec=lock();data=np.load(SOURCE/'acc_private.npz');indices=np.flatnonzero(np.isin(data['word'],OPT));u,w=data['user'][indices],data['word'][indices];assert len(indices)==621
 raw=np.load(PRIVATE/'acoustic_features_private.npz');ctc=np.load(V2/'descriptors_development_private.npz');assert np.array_equal(raw['indices'],indices) and np.array_equal(ctc['indices'],indices)
 acoustic=raw['features'];common=raw['valid']&ctc['audio_valid']&ctc['dictionary_valid']
 sources=dict(dictionary391=ctc['dictionary'],CTC391=ctc['audio'],pitch7=acoustic[:,:7],lowfreq32=acoustic[:,7:],acoustic39=acoustic)
 groups={};refhash=[];stats={};refemb=[]
 for fold,held in enumerate(FOLDS):
  training=~np.isin(w,held);path=PRIVATE/f'reference_fold{fold}_private.pt';saved=torch.load(path,weights_only=True)
  assert saved['protocol_sha256']==digest(spec) and saved['heldout_words']==held and not set(saved['fit_words'])&set(held)
  norm=np.load(PRIVATE/f'normalization_fold{fold}_private.npz');assert np.array_equal(norm['fit_indices'],indices[training])
  model=IdentityEncoder(8);model.load_state_dict(saved['model']);model.eval();x=torch.tensor((data['acc'][indices]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(data['valid'][indices])
  with torch.inference_mode():e=np.concatenate([model(x[ii],valid[ii]).numpy() for ii in np.array_split(np.arange(len(indices)),16)])
  refemb.append(e);refhash.append(sha(path));groups[fold]={};stats[fold]={}
  for feature,a in sources.items():groups[fold][feature],stats[fold][feature]=prepare(a,training)
  groups[fold]['ACC192']=e
  np.savez_compressed(PRIVATE/f'preprocessing_fold{fold}_private.npz',**{feature+'_'+k:v for feature,s in stats[fold].items() for k,v in s.items()},fit_indices=indices[training])
 np.savez_compressed(PRIVATE/'reference_embeddings_private.npz',indices=indices,embeddings=np.stack(refemb))
 # All Audio/ACC authentication tasks use reference-unseen4 words; preprocessing8words only.
 tasks=[];payload={};modelhashes={str(k):v for k,v in enumerate(refhash)}
 for fold,held in enumerate(FOLDS):
  for rotation in range(4):
   regwords=[held[(rotation+2)%4],held[(rotation+3)%4]];reg=np.array([[j for word in regwords for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)])
   cal=np.flatnonzero(w==held[(rotation+1)%4]);query=np.flatnonzero(w==held[rotation]);assert reg.shape==(10,4) and not np.isin(query,reg).any() and not np.isin(query,cal).any()
   tasks.append((fold,rotation,reg,cal,query))
   for feature,z in groups[fold].items():
    proto=normalize(z[reg].mean(1));c=score_matrix(z[cal],proto);payload[f'proto_{fold}_{rotation}_{feature}']=proto
    for backend,scores in [('cosine',c),('margin',competitor(c))]:
     payload[f'tau_{fold}_{rotation}_{feature}_{backend}']=np.array([(np.quantile(scores[u[cal]==uid,uid-1],.1)+np.quantile(scores[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
 lp=PRIVATE/'threshold_lock_private.npz';mp=OUT/'threshold_lock_public.json'
 if mp.exists():
  previous=np.load(lp);meta=json.loads(mp.read_text(encoding='utf-8'));assert meta['reference_sha256']==modelhashes
  for k,v in payload.items():assert np.array_equal(previous[k],v)
 else:
  np.savez_compressed(lp,**payload);mp.write_text(json.dumps(dict(locked_unix=time.time(),threshold_count=1440,task_count=12,feature_groups=FEATURES,
   backends=['cosine','margin'],reference_sha256=modelhashes,lock_sha256=sha(lp),authentication_query_scores_computed_before_lock=0,
   original_developer_or913query_Audio_reads=0),indent=2),encoding='utf-8')
 rows=[];errors=[]
 for fold,rotation,reg,cal,query in tasks:
  for feature,z in groups[fold].items():
   rawscore=score_matrix(z[query],payload[f'proto_{fold}_{rotation}_{feature}'])
   for backend,score in [('cosine',rawscore),('margin',competitor(rawscore))]:
    tau=payload[f'tau_{fold}_{rotation}_{feature}_{backend}'];np.savez_compressed(PRIVATE/f'scores_{fold}_{rotation}_{feature}_{backend}_private.npz',scores=score,indices=indices[query])
    for uid in range(1,11):
     m=metrics(u[query]==uid,score[:,uid-1],tau[uid-1]);ind=independent_metrics(u[query]==uid,score[:,uid-1],tau[uid-1]);errors.extend(abs(m[k]-ind[k]) for k in ind)
     rows.append(dict(fold=fold,rotation=rotation,query_word=FOLDS[fold][rotation],user=uid,feature=feature,backend=backend,**m))
 summary=[]
 for backend in ['cosine','margin']:
  for feature in FEATURES:
   rr=[r for r in rows if r['backend']==backend and r['feature']==feature];summary.append(dict(feature=feature,backend=backend,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC','TAR']}))
 assert max(errors)<1e-10
 result=dict(status='COMPLETE_FEASIBILITY_ONLY',primary='Audio-only contentcontrolled crosswordcosine diagnostic;not ACCstudent training benefit',
  folds=FOLDS,preprocessing_fit_words_per_fold=8,heldout_words_per_fold=4,K=4,windows=621,all_windows_retained=True,
  summary=summary,per_task_user=rows,comparisons=paired(rows),independent_metric_fields=len(errors),independent_metric_max_error=max(errors),scoring_precision='fixedorder float64 dot for all featuregroups;removes identical-template SIMD roundoff',
  originalDEV_or913query_Audio_reads=0,new_ACCstudent_models_trained=0,reference_seed=42,reference_models=3)
 (OUT/'identity_results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 # Candidate audit uses one reference space per batch; primary acoustic descriptor fixed39dims.
 old=torch.load(V2/'development_42_B0_private.pt',weights_only=True);model=IdentityEncoder(12);model.load_state_dict(old['model']);model.eval();norm=np.load(SOURCE/'normalization_development_private.npz')
 x=torch.tensor((data['acc'][indices]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(data['valid'][indices])
 with torch.inference_mode():old_e=np.concatenate([model(x[ii],valid[ii]).numpy() for ii in np.array_split(np.arange(len(indices)),16)])
 prng=np.random.default_rng(42+9500);trng=np.random.default_rng(42+9600);brng=np.random.default_rng(42+9000)
 audits={name:dict(count=0,active=0,old_reference_active=0,sameword=0,cosine_sum=0.,margin_sum=0.,per_user_count=np.zeros(10,dtype=int),per_user_active=np.zeros(10,dtype=int)) for name in ['ACC','dictionary391','CTC391','pitch7','lowfreq32','acoustic39']}
 overlap=[];anchor_counts=np.zeros(10,dtype=int);short16=0;batches=[];foldids=[];positive=[];ties=[];selections={name:[] for name in audits}
 for step in range(1000):
  fold=step%3;held=FOLDS[fold];order_words=brng.permutation(held);ii=np.array([j for uid in range(1,11) for word in order_words for j in brng.choice(np.flatnonzero((u==uid)&(w==word)),2,replace=False)])
  assert len(ii)==80 and np.isin(w[ii],held).all();batches.append(indices[ii]);foldids.append(fold)
  pos=np.array([prng.choice(np.flatnonzero((u[ii]==u[ii][a])&(w[ii]!=w[ii][a]))) for a in range(80)]);positive.append(pos)
  order=torch.tensor(np.stack([trng.permutation(80) for _ in range(80)]));ties.append(order.numpy());pool=candidate_pool(torch.tensor(u[ii]),torch.tensor(w[ii]),torch.tensor(common[ii]))
  e=refemb[fold][ii];acc=e@e.T;oldsim=old_e[ii]@old_e[ii].T;hard,hm=select_negatives(torch.tensor(acc),pool,order,16);shared=torch.zeros_like(pool);shared.scatter_(1,hard,hm)
  good=hm.any(1).numpy();anchor_counts+=np.bincount(u[ii][good]-1,minlength=10);short16+=int(((hm.sum(1)<16)&hm.any(1)).sum());bits={}
  for feature in audits:
   rank=acc if feature=='ACC' else groups[fold][feature][ii]@groups[fold][feature][ii].T
   neg,keep=select_negatives(torch.tensor(rank),shared,order,8);selections[feature].append(neg.numpy());n=neg.numpy();k=keep.numpy();ar=np.repeat(np.arange(80),8)[k.ravel()];nc=n[k]
   ap=acc[ar,pos[ar]];an=acc[ar,nc];gap=ap-an;oldhinge=.2+oldsim[ar,nc]-oldsim[ar,pos[ar]];active=gap<.2
   counter=audits[feature];counter['count']+=len(ar);counter['active']+=int(active.sum());counter['old_reference_active']+=int((oldhinge>0).sum());counter['sameword']+=int((w[ii][ar]==w[ii][nc]).sum())
   counter['cosine_sum']+=float(an.sum());counter['margin_sum']+=float(gap.sum());counter['per_user_count']+=np.bincount(u[ii][ar]-1,minlength=10);counter['per_user_active']+=np.bincount(u[ii][ar][active]-1,minlength=10)
   b=torch.zeros_like(pool);b.scatter_(1,neg,keep);bits[feature]=b
  n=bits['acoustic39'].sum(1);ok=n>0;overlap.append(float((((bits['acoustic39']&bits['CTC391']).sum(1)/n.clamp_min(1))[ok]).mean()))
  if (step+1)%250==0:print('CROSS_FITTED_CANDIDATES',step+1,flush=True)
 np.savez_compressed(PRIVATE/'candidate_instances_private.npz',batches=np.array(batches),fold=np.array(foldids),positive=np.array(positive),tie_order=np.array(ties),**{k:np.array(v,dtype='uint8') for k,v in selections.items()})
 candidate_summary=[]
 for name,c in audits.items():
  total=max(c['count'],1);candidate_summary.append(dict(feature=name,selected_instances=c['count'],crossfit_hinge_active_fraction=c['active']/total,
   memorized_full12_reference_active_fraction_same_pairs=c['old_reference_active']/total,sameword_fraction=c['sameword']/total,
   mean_crossfit_reference_negative_cosine=c['cosine_sum']/total,mean_crossfit_genuine_minus_negative_margin=c['margin_sum']/total,
   per_user=[dict(user=i+1,selected=int(c['per_user_count'][i]),active=int(c['per_user_active'][i])) for i in range(10)]))
 candidate=dict(status='COMPLETE',batches=1000,one_reference_space_per_batch=True,reference_fit_and_candidate_words_disjoint=True,
  same_initialization_for_references=True,reference_checkpoint_sha256=refhash,common_acoustic_eligible=int(common.sum()),ACC_windows_retained=621,
  per_user_anchors=[dict(user=i+1,valid_anchors=int(anchor_counts[i])) for i in range(10)],incomplete_Top16_anchor_fraction=short16/max(int(anchor_counts.sum()),1),
  acoustic_CTC_Top8_mean_overlap=float(np.mean(overlap)),summary=candidate_summary,
  next_candidate_mechanically_feasible=next(r for r in candidate_summary if r['feature']=='acoustic39')['crossfit_hinge_active_fraction']>0 and bool((anchor_counts>0).all()),
  all_feature_mappings_fit_other8words_only=True,originalDEV_and_formal_query_scores_read=0,no_student_training_or_auth_gain_claim=True)
 (OUT/'candidate_audit_public.json').write_text(json.dumps(candidate,indent=2),encoding='utf-8')
 print('IDENTITY_SUMMARY',json.dumps(summary),flush=True);print('CANDIDATE_FEASIBLE',candidate['next_candidate_mechanically_feasible'],flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
