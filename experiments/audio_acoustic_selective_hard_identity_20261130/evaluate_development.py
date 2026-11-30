"""ACC-only development; executable only after pretraining candidate gate passes."""
import argparse,json,time,itertools
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from context import SOURCE,PRIVATE,OUT,OPT,DEV,ARMS,IdentityEncoder,protocol,digest,sha
from evaluate import metrics,normalize
from verify import independent_metrics

def margin(s):
 other=np.broadcast_to(s[:,None,:],(len(s),10,10)).copy();other[:,np.arange(10),np.arange(10)]=-np.inf
 return s-other.max(-1)

def embed(model,x,valid):
 with torch.inference_mode():return np.concatenate([model(x[ii],valid[ii]).numpy() for ii in np.array_split(np.arange(len(x)),max(1,int(np.ceil(len(x)/40))))])

def paired(rows,seed):
 rng=np.random.default_rng(261130);draw=rng.integers(0,10,(10000,10));signs=np.array(list(itertools.product([-1,1],repeat=10)));result=[]
 for metric in ['EER','HTER','FAR','FRR','AUC']:
  group=[]
  for control in ['C0','C1','C2','C4']:
   d=[]
   for uid in range(1,11):
    a=np.mean([r[metric] for r in rows if r['arm']=='C3' and r['user']==uid and r['backend']=='margin']);b=np.mean([r[metric] for r in rows if r['arm']==control and r['user']==uid and r['backend']=='margin']);d.append(float(a-b))
   d=np.array(d);ci=np.quantile(d[draw].mean(1),[.025,.975]);p=float(np.mean(abs((signs*d).mean(1))>=abs(d.mean())-1e-12))
   group.append(dict(seed=seed,comparison='C3-'+control,metric=metric,difference=float(d.mean()),user_cluster_95CI=ci.tolist(),exact_signflip_p=p,
    per_user_difference=[dict(user=i+1,difference=float(v)) for i,v in enumerate(d)],users=10,bootstrap_replicates=10000,sign_assignments=1024))
  last=0.
  for rank,idx in enumerate(np.argsort([r['exact_signflip_p'] for r in group])):
   last=max(last,(4-rank)*group[int(idx)]['exact_signflip_p']);group[int(idx)]['Holm4_within_metric_p']=min(1.,last)
  result+=group
 return result

def run(seed):
 cg=json.loads((OUT/f'candidate_audit_seed{seed}_public.json').read_text(encoding='utf-8'));assert cg['status']=='PASS','Candidate gate failed: no authentication scores may be computed';cg['passed']=True;arms=ARMS
 d=np.load(SOURCE/'acc_private.npz');ii=np.flatnonzero(np.isin(d['word'],DEV));assert len(ii)==197
 norm=np.load(SOURCE/'normalization_development_private.npz');assert np.array_equal(norm['fit_indices'],np.flatnonzero(np.isin(d['word'],OPT)))
 x=torch.tensor((d['acc'][ii]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(d['valid'][ii]);u,w=d['user'][ii],d['word'][ii]
 zs={};hashes={}
 for arm in arms:
  p=PRIVATE/f'development_{seed}_{arm}_private.pt';s=torch.load(p,weights_only=True);assert s['protocol_sha256']==digest(protocol()) and s['steps']==1000
  model=IdentityEncoder(12);model.load_state_dict(s['model']);model.eval();zs[arm]=embed(model,x,valid);hashes[arm]=sha(p)
 payload={};folds=[]
 for fold in range(4):
  rw=[DEV[(fold+2)%4],DEV[(fold+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)])
  cal=np.flatnonzero(w==DEV[(fold+1)%4]);query=np.flatnonzero(w==DEV[fold]);assert reg.shape==(10,4) and not np.isin(query,reg).any() and not np.isin(query,cal).any();folds.append((reg,cal,query))
  for arm,z in zs.items():
   proto=normalize(z[reg].mean(1));cs=z[cal]@proto.T;payload[f'proto_{arm}_{fold}']=proto
   for backend,score in [('cosine',cs),('margin',margin(cs))]:
    payload[f'tau_{backend}_{arm}_{fold}']=np.array([(np.quantile(score[u[cal]==uid,uid-1],.1)+np.quantile(score[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
 lockpath=PRIVATE/f'threshold_lock_development_{seed}_private.npz';metapath=OUT/f'development_{seed}_threshold_lock_public.json'
 if metapath.exists():
  old=np.load(lockpath);m=json.loads(metapath.read_text(encoding='utf-8'));assert m['checkpoint_sha256']==hashes
  for k,v in payload.items():assert np.array_equal(old[k],v)
 else:
  np.savez_compressed(lockpath,**payload);metapath.write_text(json.dumps(dict(locked_unix=time.time(),threshold_count=len(arms)*80,backends=['cosine','margin'],checkpoint_sha256=hashes,
   lock_sha256=sha(lockpath),developer_query_scores_computed_before_lock=0,formal_query_scores_read=0),indent=2),encoding='utf-8')
 rows=[];errors=[]
 for fold,(reg,cal,query) in enumerate(folds):
  for arm,z in zs.items():
   raw=z[query]@payload[f'proto_{arm}_{fold}'].T
   for backend,score in [('cosine',raw),('margin',margin(raw))]:
    tau=payload[f'tau_{backend}_{arm}_{fold}'];np.savez_compressed(PRIVATE/f'devscores_{seed}_{backend}_{arm}_{fold}_private.npz',scores=score,indices=ii[query])
    for uid in range(1,11):
     m=metrics(u[query]==uid,score[:,uid-1],tau[uid-1]);ind=independent_metrics(u[query]==uid,score[:,uid-1],tau[uid-1]);errors.extend(abs(m[k]-ind[k]) for k in ind)
     rows.append(dict(seed=seed,backend=backend,arm=arm,fold=fold,word=DEV[fold],user=uid,**m))
 summary=[]
 for backend in ['cosine','margin']:
  for arm in arms:
   rr=[r for r in rows if r['backend']==backend and r['arm']==arm];summary.append(dict(backend=backend,arm=arm,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC','TAR']}))
 checks=[]
 if cg['passed']:
  look={r['arm']:r for r in summary if r['backend']=='margin'}
  for control in ['C1','C4']:
   checks.append(dict(control=control,metric='EER',improvement=look[control]['EER']-look['C3']['EER'],passed=look['C3']['EER']<=look[control]['EER']-.001))
   checks.append(dict(control=control,metric='HTER',improvement=look[control]['HTER']-look['C3']['HTER'],passed=look['C3']['HTER']<=look[control]['HTER']))
  for arm in ARMS[1:]:
   tr=json.loads((OUT/f'development_{seed}_{arm}_training_public.json').read_text(encoding='utf-8'))
   checks.append(dict(control=arm,metric='training_gradient_and_coverage',passed=max(r['weighted_hinge'] for r in tr['gradient'])>0))
 passed=cg['passed'] and all(c['passed'] for c in checks);assert max(errors)<1e-10
 result=dict(status='COMPLETE_DEVELOPMENT' if cg['passed'] else 'BASELINE_ONLY_CANDIDATE_STOP',seed=seed,trained_arms=arms,
  untrained_arms=[a for a in ARMS if a not in arms],summary=summary,per_fold_word_user=rows,comparisons=paired(rows,seed) if cg['passed'] else [],
  candidate_gate_passed=cg['passed'],development_gate_passed=passed,gate_checks=checks,independent_metric_fields=len(errors),independent_metric_max_error=max(errors),
  K=4,developer_windows=197,fit_words=OPT,developer_words=DEV,formal_query_scores_read=0,query_Audio_reads=0,scope='closedset,historical developer exploratory',protocol_sha256=digest(protocol()))
 (OUT/f'development_{seed}_results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 gate=dict(passed=passed,seed42_passed=passed if seed==42 else False,seed=seed,candidate_passed=cg['passed'],checks=checks,
  stopped_before_auxiliary_training=not cg['passed'],stop_reasons=cg['stop_reasons'] if not cg['passed'] else ([] if passed else ['development_metric_or_gradient_gate_failed']),
  further_seeds_allowed=passed if seed==42 else False,formal_allowed=False)
 (OUT/f'development_gate_seed{seed}_public.json').write_text(json.dumps(gate,indent=2),encoding='utf-8')
 if seed==42:(OUT/'development_gate_public.json').write_text(json.dumps(gate,indent=2),encoding='utf-8')
 print('SELECTIVE_DEVELOPMENT_SUMMARY',json.dumps(summary),flush=True);print('SELECTIVE_DEVELOPMENT_GATE',passed,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);a=p.parse_args();torch.set_num_threads(4)
 with threadpool_limits(limits=4):run(a.seed)
