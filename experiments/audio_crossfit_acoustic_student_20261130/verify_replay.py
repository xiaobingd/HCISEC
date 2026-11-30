import json,hashlib,argparse
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from context import ROOT,SOURCE,PRIVATE,OUT,CACHE,OPT,DEV,ARMS,IdentityEncoder,sha,digest,protocol,tensor_hash
from evaluate_development import embed
from evaluate import normalize
from verify import independent_metrics

def run(seed):
 data=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(data['word'],OPT));u,w=data['user'][fit],data['word'][fit];reverse=np.full(len(data['user']),-1,dtype=int);reverse[fit]=np.arange(len(fit))
 with np.load(PRIVATE/f'sampling_development_{seed}_private.npz') as p:sample={k:p[k] for k in p.files}
 with np.load(PRIVATE/f'selections_development_{seed}_private.npz') as p:sel={k:p[k] for k in p.files}
 acoustic=np.load(CACHE/'acoustic_features_private.npz');valid=acoustic['valid'];raw=acoustic['features'];donor=sel['donor'];assert np.array_equal(np.sort(donor),np.arange(len(fit))) and np.all(w[donor]==w) and np.all(u[donor][valid]!=u[valid]) and np.array_equal(valid[donor],valid)
 ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings'];ctc=np.load(ROOT/'outputs/vr261119_10x40_raw_acc/phonetic_aware_contrastive_v2_20261130/descriptors_development_private.npz')['audio'];zs={};cs={}
 for fold in range(3):
  p=np.load(CACHE/f'preprocessing_fold{fold}_private.npz');z=(np.where(np.isfinite(raw),raw,p['acoustic39_median'])-p['acoustic39_mean'])/p['acoustic39_std'];zs[fold]=normalize(z)
  cs[fold]=normalize((ctc-p['CTC391_mean'])/p['CTC391_std'])
 checked=0
 for step in [0,99,499,999]:
  fold=step%3;ii=reverse[sample['batches'][step]];e=ref[fold][ii];r=e@e.T
  ranks={'B1':r,'B2':cs[fold][ii]@cs[fold][ii].T,'B3':zs[fold][ii]@zs[fold][ii].T,'B4':zs[fold][donor[ii]]@zs[fold][donor[ii]].T}
  for anchor in range(80):
   pool=np.flatnonzero((u[ii]!=u[ii[anchor]])&valid[ii]&valid[ii[anchor]]);prio=np.empty(80,dtype=int);prio[sample['tie_order'][step,anchor]]=np.arange(80)
   hard=pool[np.lexsort((prio[pool],-r[anchor,pool]))[:16]];pos=sample['positive'][step,anchor];assert u[ii[pos]]==u[ii[anchor]] and w[ii[pos]]!=w[ii[anchor]]
   for arm,rank in ranks.items():
    expected=hard[np.lexsort((prio[hard],-rank[anchor,hard]))[:8]];keep=sel[arm+'_keep'][step,anchor];assert np.array_equal(expected,sel[arm+'_negative'][step,anchor][keep]);checked+=len(expected)
 gate=json.loads((OUT/f'candidate_gate_seed{seed}_public.json').read_text());assert sha(PRIVATE/f'selections_development_{seed}_private.npz')==gate['private_selection_cache_sha256']
 ii=np.flatnonzero(np.isin(data['word'],DEV));norm=np.load(SOURCE/'normalization_development_private.npz');x=torch.tensor((data['acc'][ii]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vm=torch.tensor(data['valid'][ii]);du,dw=data['user'][ii],data['word'][ii]
 lock=np.load(PRIVATE/f'threshold_lock_development_{seed}_private.npz');meta=json.loads((OUT/f'development_{seed}_threshold_lock_public.json').read_text());assert sha(PRIVATE/f'threshold_lock_development_{seed}_private.npz')==meta['lock_sha256']
 result=json.loads((OUT/f'development_{seed}_results_public.json').read_text());initial=[];batch=[];positive=[];ties=[];errors=[];scoreerr=0.;tauerr=0.
 for arm in ARMS:
  path=PRIVATE/f'development_{seed}_{arm}_private.pt';s=torch.load(path,weights_only=True);assert sha(path)==meta['checkpoint_sha256'][arm] and s['protocol_sha256']==digest(protocol())
  torch.manual_seed(seed);model=IdentityEncoder(12);assert tensor_hash(model.state_dict())==s['initial_sha256'];model.load_state_dict(s['model']);model.eval();z=embed(model,x,vm)
  initial.append(s['initial_sha256']);batch.append(s['batch_sha256']);positive.append(s['positive_sha256']);ties.append(s['tie_sha256'])
  for fold in range(4):
   rw=[DEV[(fold+2)%4],DEV[(fold+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((du==uid)&(dw==word))[:2]] for uid in range(1,11)]);cal=np.flatnonzero(dw==DEV[(fold+1)%4]);query=np.flatnonzero(dw==DEV[fold]);proto=normalize(z[reg].mean(1));c=z[cal]@proto.T;q=z[query]@proto.T
   for backend in ['cosine','margin']:
    transform=(lambda a:a) if backend=='cosine' else (lambda a:np.array([[r[j]-max(r[k] for k in range(10) if k!=j) for j in range(10)] for r in a],dtype=a.dtype))
    cc,qq=transform(c),transform(q);tau=np.array([(np.quantile(cc[du[cal]==uid,uid-1],.1)+np.quantile(cc[du[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
    old=np.load(PRIVATE/f'devscores_{seed}_{backend}_{arm}_{fold}_private.npz');scoreerr=max(scoreerr,float(abs(old['scores']-qq).max()));tauerr=max(tauerr,float(abs(tau-lock[f'tau_{backend}_{arm}_{fold}']).max()))
    for row in result['per_fold_word_user']:
     if (row['arm'],row['fold'],row['backend'])!=(arm,fold,backend):continue
     uid=row['user'];ind=independent_metrics(du[query]==uid,qq[:,uid-1],tau[uid-1]);errors.extend(abs(row[k]-ind[k]) for k in ind)
  print('STUDENT_VERIFIED',seed,arm,flush=True)
 assert all(len(set(a))==1 for a in [initial,batch,positive,ties]) and scoreerr<1e-7 and tauerr<1e-7 and max(errors)<1e-10
 public=dict(status='PASS',seed=seed,matched_initialization_batches_positives_ties=True,models=5,independent_selected_index_checks=checked,predeclared_selection_check_steps=[0,99,499,999],
  B4_preservesword_and_breaksidentity=True,score_replay_max_error=scoreerr,threshold_replay_max_error=tauerr,independent_metric_fields=len(errors),independent_metric_max_error=max(errors),formal913_query_scores_read=0)
 (OUT/f'verification_seed{seed}_public.json').write_text(json.dumps(public,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);a=p.parse_args();torch.set_num_threads(4)
 with threadpool_limits(limits=4):run(a.seed)
