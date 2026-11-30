"""Fixed coefficient competitor-margin backend on all15 immutable formal models."""
import sys,json,time,itertools,argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_articulation_cross_content_20261128'))
from formal_evaluate import inputs,load_model,embed,SEEDS,ARMS,FAMILIES,METRICS,aggregate,paired_stats
from formal_train import SOURCE,PRIVATE as OLDPRIVATE,OUT as OLDOUT,sha,digest
from evaluate import metrics
from verify import independent_metrics
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/closedset_margin_20261130'
OUT=ROOT/'outputs/vr261130_audio_closedset_margin'
DEVELOPMENT=ROOT/'outputs/vr261130_audio_articulation_branch_identity'

def margin(scores):
 s=np.asarray(scores);assert s.ndim==2 and s.shape[1]==10
 other=np.broadcast_to(s[:,None,:],(len(s),10,10)).copy();other[:,np.arange(10),np.arange(10)]=-np.inf
 return s-other.max(-1)

def spec():
 return dict(method='s_target-max(s_other9registered)',coefficient=1.,models=15,seeds=SEEDS,arms=ARMS,K=12,query_windows=913,
  scope='closedset all10registered identities;requires other9templates at inference;not open-set evidence',
  unchanged='all model weights,ACC-only enrollment/query features,registered samples,querywindows,calibrationwords,threshold formula',
  no_query_Audio=True,no_hyperparameter_scan=True,thresholds='all150 locked before any transformed formalquery score',
  source_protocol_sha256=sha(OLDOUT/'formal_protocol_public.json'),source_results_sha256=sha(OLDOUT/'formal_results_public.json'),
  source_threshold_lock_sha256=sha(OLDOUT/'formal_threshold_lock_public.json'),
  development_gate_sha256=sha(DEVELOPMENT/'cohort_formal_gate_public.json'),development_results_sha256=sha(DEVELOPMENT/'cohort_score_results_public.json'),
  primary='English equal-short/long family,user macro,then3seedmean',
  backend_statistics='margin-rawcosine perarm;10userclusters,10000bootstrap,1024signflips,Holm5 withinmetric;EERprimary,otherssecondary',
  Audio_statistics='A3-A0/A1/A2/A4 onmargin;Holm4;do not attribute shared backend gain to Audio',
  interpretation='fixed rule developed on4historicaldeveloperwords;913querypool historically evaluated;exploratory3seed validation,not newblindtest')

def lock():
 PRIVATE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 raw=json.loads((DEVELOPMENT/'development_42_results_public.json').read_text(encoding='utf-8'));dev=json.loads((DEVELOPMENT/'cohort_score_results_public.json').read_text(encoding='utf-8'))
 rr={r['arm']:r for r in raw['summary']};dd={r['arm']:r for r in dev['summary']}
 checks=[dict(arm=arm,metric=k,improvement=rr[arm][k]-dd[arm][k],passed=dd[arm][k]<=rr[arm][k]-.001) for arm in ['BASE','F1'] for k in ['EER','HTER']]
 assert all(c['passed'] for c in checks)
 p=OUT/'protocol_public.json';s=spec()
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==s
 else:p.write_text(json.dumps(s,indent=2),encoding='utf-8')
 (OUT/'development_gate_public.json').write_text(json.dumps(dict(passed=True,checks=checks,coefficient_selected_on_queries=False),indent=2),encoding='utf-8')
 return s

def calibrate():
 s=lock();data,x,valid=inputs();u=data['user'];old=np.load(OLDPRIVATE/'threshold_lock_private.npz');cal=old['calibration_indices'];reg=old['registration_indices']
 oldmeta=json.loads((OLDOUT/'formal_threshold_lock_public.json').read_text(encoding='utf-8'));values=[];payload=dict(calibration_indices=cal,registration_indices=reg);hashes=[];count=0
 for seed in SEEDS:
  for arm in ARMS:
   model,_,path=load_model(seed,arm);assert sha(path)==oldmeta['checkpoint_sha256'][count]
   proto=old[f'templates_{seed}_{arm}'];z,_=embed(model,x,valid,cal,arm);score=margin(z@proto.T)
   tau=np.array([(np.quantile(score[u[cal]==uid,uid-1],.1)+np.quantile(score[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
   payload[f'templates_{seed}_{arm}']=proto;values.append(tau);hashes.append(sha(path));count+=1
 payload['thresholds']=np.array(values);p=PRIVATE/'threshold_lock_private.npz';meta=OUT/'threshold_lock_public.json'
 if meta.exists():
  prev=json.loads(meta.read_text(encoding='utf-8'));stored=np.load(p);assert prev['checkpoint_sha256']==hashes
  for k,v in payload.items():assert np.array_equal(stored[k],v)
 else:
  assert not (OUT/'query_phase_public.json').exists();np.savez_compressed(p,**payload)
  meta.write_text(json.dumps(dict(status='LOCKED',locked_unix=time.time(),threshold_count=150,models=15,checkpoint_sha256=hashes,
   lock_sha256=sha(p),protocol_sha256=digest(s),transformed_query_scores_computed_before_lock=0,query_Audio_reads=0),indent=2),encoding='utf-8')
 print('MARGIN_ALL150_THRESHOLDS_LOCKED',flush=True)

def backend_stats(new,old):
 rng=np.random.default_rng(261130);draw=rng.integers(0,10,(10000,10));signs=np.array(list(itertools.product([-1,1],repeat=10)));result=[]
 for metric in METRICS:
  group=[]
  for arm in ARMS:
   delta=[]
   for uid in range(1,11):
    a=np.mean([r[metric] for r in new if r['arm']==arm and r['user']==uid and r['family']!='chinese']);b=np.mean([r[metric] for r in old if r['arm']==arm and r['user']==uid and r['family']!='chinese']);delta.append(float(a-b))
   d=np.array(delta);p=float(np.mean(abs((signs*d).mean(1))>=abs(d.mean())-1e-12));ci=np.quantile(d[draw].mean(1),[.025,.975])
   seed_delta={str(seed):float(np.mean([r[metric] for r in new if r['arm']==arm and r['seed']==seed and r['family']!='chinese'])-
    np.mean([r[metric] for r in old if r['arm']==arm and r['seed']==seed and r['family']!='chinese'])) for seed in SEEDS}
   group.append(dict(arm=arm,metric=metric,comparison='margin-rawcosine',difference=float(d.mean()),user_cluster_95CI=ci.tolist(),exact_signflip_p=p,
    per_user_difference=[dict(user=i+1,difference=v) for i,v in enumerate(delta)],per_seed_difference=seed_delta,users=10,bootstrap_replicates=10000,sign_assignments=1024))
  last=0.
  for rank,idx in enumerate(np.argsort([r['exact_signflip_p'] for r in group])):
   last=max(last,(5-rank)*group[int(idx)]['exact_signflip_p']);group[int(idx)]['Holm5_within_metric_p']=min(1.,last)
  result+=group
 return result

def query():
 s=spec();lock=np.load(PRIVATE/'threshold_lock_private.npz');meta=json.loads((OUT/'threshold_lock_public.json').read_text(encoding='utf-8'))
 assert sha(PRIVATE/'threshold_lock_private.npz')==meta['lock_sha256'] and meta['protocol_sha256']==digest(s)
 qp=OUT/'query_phase_public.json'
 if not qp.exists():qp.write_text(json.dumps(dict(started_unix=time.time(),all_thresholds_prelocked=150,lock_sha256=meta['lock_sha256'],query_Audio_reads=0),indent=2),encoding='utf-8')
 data,x,valid=inputs();u,w=data['user'],data['word'];qi=np.flatnonzero(np.isin(w,sum(FAMILIES.values(),[])));assert len(qi)==913
 rows=[];words=[];allrows=[];errs=[];raw_errors=[];count=0
 for seed in SEEDS:
  for arm in ARMS:
   model,_,path=load_model(seed,arm);assert sha(path)==meta['checkpoint_sha256'][count]
   z,_=embed(model,x,valid,qi,arm);raw=z@lock[f'templates_{seed}_{arm}'].T;score=margin(raw);tau=lock['thresholds'][count]
   previous=np.load(OLDPRIVATE/f'query_scores_{seed}_{arm}_private.npz');assert np.array_equal(previous['indices'],qi)
   raw_errors.append(float(abs(previous['scores']-raw).max()));assert raw_errors[-1]<1e-7
   # Direct independent max loop verifies exclusion of the claimed identity.
   manual=np.empty_like(raw)
   for i in range(len(raw)):
    for j in range(10):manual[i,j]=raw[i,j]-max(raw[i,k] for k in range(10) if k!=j)
   assert np.array_equal(manual,score)
   np.savez_compressed(PRIVATE/f'scores_{seed}_{arm}_private.npz',scores=score,indices=qi)
   def append(target,keep,**labels):
    for uid in range(1,11):
     m=metrics(u[qi][keep]==uid,score[keep,uid-1],tau[uid-1]);ind=independent_metrics(u[qi][keep]==uid,manual[keep,uid-1],tau[uid-1]);errs.extend(abs(m[k]-ind[k]) for k in METRICS)
     target.append(dict(seed=seed,arm=arm,user=uid,**labels,**m))
   for family,wordlist in FAMILIES.items():
    append(rows,np.isin(w[qi],wordlist),family=family)
    for word in wordlist:append(words,w[qi]==word,family=family,word=word)
   append(allrows,np.ones(len(qi),dtype=bool),family='all_queries');count+=1;print('MARGIN_QUERY_COMPLETE',seed,arm,flush=True)
 assert max(errs)<1e-10
 summary=aggregate(rows)
 for arm in ARMS:
  rr=[r for r in allrows if r['arm']==arm];summary.append(dict(arm=arm,family='all_queries',**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
 old=json.loads((OLDOUT/'formal_results_public.json').read_text(encoding='utf-8'))
 wordfiles=[]
 for seed in SEEDS:
  filename=f'word_user_seed{seed}_public.json';rr=[r for r in words if r['seed']==seed];assert len(rr)==750
  (OUT/filename).write_text(json.dumps(dict(seed=seed,rows=rr),indent=2),encoding='utf-8');wordfiles.append(filename)
 result=dict(status='COMPLETE',models=15,seeds=SEEDS,registration_K=12,query_windows=913,scope=s['scope'],
  summary=summary,raw_cosine_summary=old['summary'],per_seed_user=rows,per_seed_word_user_files=wordfiles,per_seed_all_query_user=allrows,
  backend_comparisons=backend_stats(rows,old['per_seed_user']),Audio_comparisons=paired_stats(rows),metrics_units='fractions,not percentages',
  query_Audio_reads=0,no_user_word_filter=True,coefficient_fixed_before_queries=1.,protocol_sha256=digest(s))
 (OUT/'results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 (OUT/'verification_public.json').write_text(json.dumps(dict(status='PASS',models=15,metric_fields_checked=len(errs),independent_metric_max_absolute_error=max(errs),
  raw_cosine_reextraction_max_absolute_error=max(raw_errors),source_weights_templates_and_windows_unchanged=True,
  independent_direct_loop_transform=True,all150thresholds_locked_before_scoring=True,query_Audio_reads=0),indent=2),encoding='utf-8')
 print('MARGIN_SUMMARY',json.dumps([r for r in summary if r['family']=='english_primary']),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['calibrate','query'],required=True);a=p.parse_args();torch.set_num_threads(4)
 with threadpool_limits(limits=4):calibrate() if a.phase=='calibrate' else query()
