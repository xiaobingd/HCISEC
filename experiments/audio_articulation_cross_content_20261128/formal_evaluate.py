"""All150 thresholds lock before15-model ACC-only scoring; user-cluster paired statistics."""
import argparse,json,itertools,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from formal_train import ROOT,SOURCE,PRIVATE,OUT,SEEDS,ARMS,FIT,sha,digest,protocol
from common import Student
from evaluate import metrics,normalize
from prepare_acc import CAL,SHORT,LONG,CHINESE
from model import Complement
FAMILIES=dict(english_short=SHORT,english_long=LONG,chinese=CHINESE)
METRICS=['EER','HTER','FAR','FRR','AUC','TAR']

def inputs():
 data=np.load(SOURCE/'acc_private.npz');norm=np.load(PRIVATE/'normalization_private.npz')
 assert np.array_equal(norm['fit_indices'],np.flatnonzero(np.isin(data['word'],FIT)))
 x=torch.tensor((data['acc']-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(data['valid'])
 return data,x,valid

def load_model(seed,arm):
 base=Student(392,16)
 if arm=='A0':
  path=SOURCE/f'final_{seed}_T0_private.pt';saved=torch.load(path,weights_only=True);base.load_state_dict(saved['model']);model=base
 else:
  path=PRIVATE/f'final_{seed}_{arm}_private.pt';saved=torch.load(path,weights_only=True)
  assert saved['protocol_sha256']==digest(protocol()) and saved['steps']==1500
  model=Complement(base);model.load_state_dict(saved['model'])
 model.eval();return model,saved,path

def embed(model,x,valid,indices,arm):
 out=[];route_sum=np.zeros(5);hardcount=np.zeros(5);entropy_sum=0.;frames=0;support_sum=np.zeros(5);zero_error=0.
 with torch.inference_mode():
  for ii in np.array_split(indices,max(1,int(np.ceil(len(indices)/64)))):
   if arm=='A0':z=model(x[ii],valid[ii],auxiliary=False)[0]
   else:
    z,logits,h,r,zb,za=model(x[ii],valid[ii],.5)
    q=logits.softmax(-1);vm=valid[ii];route_sum+=r.sum((0,1)).numpy();hardcount+=np.bincount(q.argmax(-1)[vm].numpy(),minlength=5)
    entropy_sum+=float((-(q*q.clamp_min(1e-12).log()).sum(-1)*vm).sum());frames+=int(vm.sum())
    support_sum+=(r.sum(1)/5).clamp(max=1).sum(0).numpy()
    # This is an invariant check, not alternative query tuning.
    z0=model(x[ii],valid[ii],0)[0]
    zero_error=max(zero_error,float((z0[:,:192]-zb).abs().max()),float(z0[:,192:].abs().max()))
   out.append(z.numpy())
 result=np.concatenate(out);assert np.isfinite(result).all() and np.allclose(np.linalg.norm(result,axis=1),1,atol=1e-5)
 diag=dict(gamma0_max_absolute_error=zero_error)
 if frames:diag.update(soft_route_distribution=(route_sum/route_sum.sum()).tolist(),hard_route_distribution=(hardcount/frames).tolist(),route_entropy=entropy_sum/frames,mean_support=(support_sum/len(indices)).tolist())
 return result,diag

def calibrate():
 assert (OUT/'formal_protocol_public.json').exists()
 for seed in SEEDS:
  for arm in ARMS[1:]:assert (PRIVATE/f'final_{seed}_{arm}_private.pt').exists()
 data,x,valid=inputs();u,w=data['user'],data['word'];reg=data['registration_indices'];cal=np.flatnonzero(np.isin(w,CAL))
 assert reg.shape==(10,12) and len(cal)==233 and not np.isin(cal,reg).any()
 thresholds=[];payload=dict(calibration_indices=cal,registration_indices=reg);hashes=[];models=[]
 for seed in SEEDS:
  for arm in ARMS:
   model,saved,path=load_model(seed,arm);dim=192 if arm=='A0' else 256
   zr,_=embed(model,x,valid,reg.ravel(),arm);proto=normalize(zr.reshape(10,12,dim).mean(1))
   zc,_=embed(model,x,valid,cal,arm);scores=zc@proto.T;tau=[]
   for uid in range(1,11):tau.append((np.quantile(scores[u[cal]==uid,uid-1],.1)+np.quantile(scores[u[cal]!=uid,uid-1],.95))/2)
   payload[f'templates_{seed}_{arm}']=proto;thresholds.append(tau);hashes.append(sha(path));models.append(dict(seed=seed,arm=arm))
   state=saved['model']
   allowed=('backbone.','attention.','identity.') if arm=='A0' else ('base.backbone.','base.attention.','base.identity.','encoder.','router.','shared.','centers','center_support')
   deploy={k:v for k,v in state.items() if k.startswith(allowed)}
   torch.save(dict(encoder=deploy,gamma=.5 if arm!='A0' else 0,templates=torch.tensor(proto),thresholds=torch.tensor(tau),input='rawACC only; no queryAudio/noWordLabel'),PRIVATE/f'deploy_{seed}_{arm}_private.pt')
 payload['thresholds']=np.asarray(thresholds);lockpath=PRIVATE/'threshold_lock_private.npz';publicpath=OUT/'formal_threshold_lock_public.json'
 if publicpath.exists():
  previous=json.loads(publicpath.read_text(encoding='utf-8'));old=np.load(lockpath)
  assert previous['checkpoint_sha256']==hashes
  for k,v in payload.items():assert np.array_equal(old[k],v),k
  print('ALL150_THRESHOLD_LOCK_REPLAYED',flush=True);return
 assert not (OUT/'formal_query_phase_public.json').exists()
 np.savez_compressed(lockpath,**payload)
 publicpath.write_text(json.dumps(dict(status='LOCKED',count=150,models=models,checkpoint_sha256=hashes,lock_sha256=sha(lockpath),
  protocol_sha256=digest(protocol()),formula='(genuineCalQ10+all9ImpostorCalQ95)/2;linearQuantiles',locked_unix=time.time(),
  query_scores_computed_before_lock=0,query_Audio_reads=0),indent=2),encoding='utf-8')
 print('ALL150_THRESHOLDS_LOCKED_BEFORE_QUERY_SCORING',flush=True)

def paired_stats(rows):
 rng=np.random.default_rng(261129);draw=rng.integers(0,10,size=(10000,10));signs=np.array(list(itertools.product([-1,1],repeat=10)))
 result=[]
 for metric in METRICS:
  group=[]
  for control in ['A0','A1','A2','A4']:
   differences=[]
   for uid in range(1,11):
    a=np.mean([r[metric] for r in rows if r['user']==uid and r['arm']=='A3' and r['family']!='chinese'])
    b=np.mean([r[metric] for r in rows if r['user']==uid and r['arm']==control and r['family']!='chinese'])
    differences.append(float(a-b))
   d=np.asarray(differences);delta=float(d.mean());ci=np.quantile(d[draw].mean(1),[.025,.975]);p=float(np.mean(abs((signs*d).mean(1))>=abs(delta)-1e-12))
   seed_diff={str(seed):float(np.mean([r[metric] for r in rows if r['seed']==seed and r['arm']=='A3' and r['family']!='chinese'])-
    np.mean([r[metric] for r in rows if r['seed']==seed and r['arm']==control and r['family']!='chinese'])) for seed in SEEDS}
   direction=1 if metric in ['AUC','TAR'] else -1
   group.append(dict(comparison='A3-'+control,metric=metric,mean_difference=delta,user_cluster_bootstrap_95CI=ci.tolist(),exact_user_signflip_p=p,
    per_user_difference=[dict(user=i+1,difference=v) for i,v in enumerate(differences)],per_seed_difference=seed_diff,
    users_improved=int(np.sum(direction*d>1e-8)),seeds_improved=int(sum(direction*v>1e-8 for v in seed_diff.values())),
    users=10,bootstrap_replicates=10000,signflip_assignments=1024,primary_metric=(metric=='EER'),interpretation='positive favorsA3' if direction==1 else 'negative favorsA3'))
  last=0.
  for rank,idx in enumerate(np.argsort([r['exact_user_signflip_p'] for r in group])):
   last=max(last,(4-rank)*group[int(idx)]['exact_user_signflip_p']);group[int(idx)]['Holm4_within_metric_p']=min(1.,last)
  result+=group
 return result

def aggregate(rows):
 result=[]
 for arm in ARMS:
  for family in list(FAMILIES)+['english_primary']:
   rr=[r for r in rows if r['arm']==arm and (r['family']==family or (family=='english_primary' and r['family']!='chinese'))]
   per_seed=[dict(seed=seed,**{k:float(np.mean([r[k] for r in rr if r['seed']==seed])) for k in METRICS}) for seed in SEEDS]
   result.append(dict(arm=arm,family=family,**{k:float(np.mean([r[k] for r in rr])) for k in METRICS},
    seed_standard_deviation={k:float(np.std([r[k] for r in per_seed],ddof=1)) for k in METRICS},per_seed=per_seed))
 return result

def query():
 public=json.loads((OUT/'formal_threshold_lock_public.json').read_text(encoding='utf-8'));assert public['count']==150 and sha(PRIVATE/'threshold_lock_private.npz')==public['lock_sha256']
 path=OUT/'formal_query_phase_public.json'
 if not path.exists():path.write_text(json.dumps(dict(started_unix=time.time(),all_thresholds_locked=150,threshold_lock_sha256=public['lock_sha256'],query_Audio_reads=0),indent=2),encoding='utf-8')
 data,x,valid=inputs();u,w=data['user'],data['word'];indices=np.flatnonzero(np.isin(w,SHORT+LONG+CHINESE));assert len(indices)==913
 lock=np.load(PRIVATE/'threshold_lock_private.npz');rows=[];wordrows=[];allrows=[];diagnostics=[];counter=0
 for seed in SEEDS:
  for arm in ARMS:
   model,saved,path=load_model(seed,arm);assert sha(path)==public['checkpoint_sha256'][counter]
   z,diag=embed(model,x,valid,indices,arm);proto=lock[f'templates_{seed}_{arm}'];score=z@proto.T;tau=lock['thresholds'][counter]
   np.savez_compressed(PRIVATE/f'query_scores_{seed}_{arm}_private.npz',scores=score,indices=indices)
   for uid in range(1,11):allrows.append(dict(seed=seed,arm=arm,family='all_queries',user=uid,**metrics(u[indices]==uid,score[:,uid-1],tau[uid-1])))
   for family,wordlist in FAMILIES.items():
    keep=np.isin(w[indices],wordlist)
    for uid in range(1,11):rows.append(dict(seed=seed,arm=arm,family=family,user=uid,**metrics(u[indices][keep]==uid,score[keep,uid-1],tau[uid-1])))
    for word in wordlist:
     take=w[indices]==word
     for uid in range(1,11):wordrows.append(dict(seed=seed,arm=arm,family=family,word=word,user=uid,**metrics(u[indices][take]==uid,score[take,uid-1],tau[uid-1])))
   # Fused cosine decomposes into these two contributions; aggregate only, no sample scores published.
   if arm!='A0':
    part_base=z[:,:192]@proto[:,:192].T;part_art=z[:,192:]@proto[:,192:].T;assert np.allclose(score,part_base+part_art,atol=1e-6)
    contribution=[]
    for family,wordlist in FAMILIES.items():
     keep=np.isin(w[indices],wordlist)
     for uid in range(1,11):
      genuine=keep&(u[indices]==uid);impostor=keep&(u[indices]!=uid)
      contribution.append(dict(family=family,user=uid,base_genuine_mean=float(part_base[genuine,uid-1].mean()),base_impostor_mean=float(part_base[impostor,uid-1].mean()),
       supplement_genuine_mean=float(part_art[genuine,uid-1].mean()),supplement_impostor_mean=float(part_art[impostor,uid-1].mean())))
    diag['score_contribution_per_family_user']=contribution
   diagnostics.append(dict(seed=seed,arm=arm,**diag));counter+=1
   print('FORMAL_QUERY_COMPLETE',seed,arm,flush=True)
 summary=aggregate(rows)
 for arm in ARMS:
  rr=[row for row in allrows if row['arm']==arm]
  summary.append(dict(arm=arm,family='all_queries',**{k:float(np.mean([row[k] for row in rr])) for k in METRICS},
   aggregation='pool all913 queries within user,then user macro and seed mean;descriptive,not predeclared English primary',
   per_seed=[dict(seed=seed,**{k:float(np.mean([row[k] for row in rr if row['seed']==seed])) for k in METRICS}) for seed in SEEDS]))
 result=dict(status='COMPLETE',scope='closedset knownidentities crossword,historical queries exploratory',protocol_sha256=digest(protocol()),seeds=SEEDS,models=15,users=10,
  registration_K=12,query_windows=913,query_counts={k:int(np.isin(w[indices],v).sum()) for k,v in FAMILIES.items()},
  metrics_units='fractions,not percentages',primary='English equal short/long family then user macro then seed mean',summary=summary,
  per_seed_user=rows,per_seed_word_user=wordrows,per_seed_all_query_user=allrows,comparisons=paired_stats(rows),query_Audio_reads=0,all9impostoridentities=True,
  sameword_matched_diagnostic=dict(status='NOT_COMPARABLE',K=12,reason='insufficient independent sameword registration windows;no posthoc K reduction or query reuse'))
 (OUT/'formal_results_public.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'formal_routing_fusion_diagnostic_public.json').write_text(json.dumps(dict(rows=diagnostics,query_Audio_reads=0),indent=2),encoding='utf-8')
 print('FORMAL_SUMMARY',json.dumps([r for r in result['summary'] if r['family']=='english_primary']),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['calibrate','query'],required=True);a=p.parse_args();torch.set_num_threads(4)
 with threadpool_limits(limits=4):calibrate() if a.phase=='calibrate' else query()
