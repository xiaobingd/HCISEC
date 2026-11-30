import json,hashlib
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from audit_prototypes import SOURCE,CACHE,PRIVATE,OUT,OPT,FOLDS,ROOT,sha,unit
from context import IdentityEncoder,DEV,tensor_hash
from objective import Predictor
from verify import independent_metrics

def run():
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];raw=np.load(CACHE/'acoustic_features_private.npz');valid=raw['valid'];raw=raw['features'];maximum=0.;checks=0
 for fold,held in enumerate(FOLDS):
  c=np.load(PRIVATE/f'prototype_fold{fold}_private.npz');training=~np.isin(w,held);ok=training&valid;mean=raw[ok].astype('float64').mean(0);std=np.maximum(raw[ok].astype('float64').std(0),1e-6);t=(np.where(np.isfinite(raw),raw,mean)-mean)/std;words=[word for word in OPT if word not in held]
  assert np.array_equal(c['train_indices'],fit[training]) and np.array_equal(c['held_indices'],fit[~training]);assert np.allclose(mean,c['mean'],atol=1e-14) and np.allclose(std,c['std'],atol=1e-14)
  for uid in range(1,11):
   averages=np.array([t[(u==uid)&(w==word)&valid].sum(0)/int(((u==uid)&(w==word)&valid).sum()) for word in words]);p=averages.sum(0)/len(words);maximum=max(maximum,float(abs(p-c['prototype'][uid-1]).max()));checks+=39
   for j in range(len(words)):maximum=max(maximum,float(abs(np.delete(averages,j,axis=0).mean(0)-c['leaveonewordout'][uid-1,j]).max()));checks+=39
 c=np.load(PRIVATE/'development_targets_private.npz');assert np.array_equal(c['indices'],fit);assert np.all(valid[c['donor'][valid]]) and np.all(u[c['donor'][valid]]==u[valid]) and np.all(w[c['donor'][valid]]==w[valid]) and np.all(c['donor'][valid]!=np.flatnonzero(valid))
 assert np.array_equal(np.sort(c['identity_permutation']),np.arange(10)) and np.all(c['identity_permutation']!=np.arange(10))
 for sl in [slice(0,7),slice(7,None)]:assert abs(np.mean(c['code'][:,sl]**2)-np.mean(c['prototype'][:,sl]**2))<1e-12
 assert np.max(abs(c['code'].mean(0)))<1e-12
 for batch in c['batches']:
  assert len(batch)==80 and len(np.unique(batch))==80 and len(np.unique(w[batch]))==4 and np.all(np.bincount(u[batch],minlength=11)[1:]==8)
 for i,(uid,word) in enumerate(zip(u,w)):
  j=OPT.index(int(word));assert np.allclose(c['E2'][i],c['leaveonewordout'][uid-1,j],atol=1e-12);assert np.allclose(c['E3'][i],c['leaveonewordout'][c['identity_permutation'][uid-1],j],atol=1e-12)
 assert np.array_equal(c['E4'],c['code'][u-1]);assert np.array_equal(c['E5'],c['E6'][c['donor']]);assert np.allclose(c['E6'][valid],(raw[valid]-c['mean'])/c['std'],atol=1e-12)
 for i,(uid,word) in enumerate(zip(u,w)):
  if not valid[i]:continue
  wordmeans=np.stack([((raw[(u==uid)&(w==v)&valid]-c['mean'])/c['std']).mean(0) for v in OPT if v!=word]);maximum=max(maximum,float(abs(wordmeans.mean(0)-c['E2'][i]).max()));checks+=39
 assert maximum<1e-10
 drows=json.loads((OUT/'development_results_public.json').read_text());meta=json.loads((OUT/'threshold_lock_public.json').read_text());lock=np.load(PRIVATE/'threshold_lock_private.npz');assert sha(PRIVATE/'threshold_lock_private.npz')==meta['lock_sha256'];cached=np.load(PRIVATE/'development_embeddings_private.npz');ii=cached['indices'];assert np.array_equal(ii,np.flatnonzero(np.isin(d['word'],DEV)));du,dw=d['user'][ii],d['word'][ii];norm=np.load(SOURCE/'normalization_development_private.npz');assert np.array_equal(norm['fit_indices'],fit)
 x=torch.tensor((d['acc'][ii]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vm=torch.tensor(d['valid'][ii]);basepath=ROOT/'outputs/vr261119_10x40_raw_acc/phonetic_aware_contrastive_v2_20261130/development_42_B0_private.pt';s=torch.load(basepath,weights_only=True);assert s['fit_words']==OPT and s['steps']==1000;model=IdentityEncoder(12);model.load_state_dict(s['model']);model.eval()
 with torch.inference_mode():e=np.concatenate([model(x[j],vm[j]).numpy() for j in np.array_split(np.arange(len(ii)),6)]).astype('float64')
 features={'E0':e};init=[];bh=hashlib.sha256(c['batches'].tobytes()).hexdigest()
 for arm in ['E1','E2','E3','E4','E5','E6']:
  path=PRIVATE/f'development_42_{arm}_private.pt';s=torch.load(path,weights_only=True);assert s['steps']==1000 and s['batch_sha256']==bh and s['base_sha256']==sha(basepath) and sha(path)==meta['checkpoint_sha256'][arm]
  torch.manual_seed(42);model=Predictor('P3');head=torch.nn.Linear(231,10,bias=False);assert tensor_hash(model.state_dict())+tensor_hash(head.state_dict())==s['initial_sha256'];init.append(s['initial_sha256']);model.load_state_dict(s['branch']);model.eval()
  with torch.inference_mode():r=np.concatenate([model(x[j],vm[j]).numpy() for j in np.array_split(np.arange(len(ii)),6)]).astype('float64')
  features[arm+'_branch']=unit(r);features[arm]=unit(np.concatenate([e,.5*unit(r)],1))
 assert len(set(init))==1
 scoreerr=0.;tauerr=0.;fieldcount=0;metricerr=0.;featureerr=max(float(abs(z-cached[arm]).max()) for arm,z in features.items())
 def dot(z,p):return np.einsum('nd,ud->nu',z,p,optimize=False)
 def margin(a):return np.stack([a[:,uid]-np.delete(a,uid,axis=1).max(1) for uid in range(10)],1)
 for fold in range(4):
  rw=[DEV[(fold+2)%4],DEV[(fold+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((du==uid)&(dw==word))[:2]] for uid in range(1,11)]);cal=np.flatnonzero(dw==DEV[(fold+1)%4]);query=np.flatnonzero(dw==DEV[fold]);assert set(dw[reg].ravel()).isdisjoint(dw[query]) and set(dw[cal]).isdisjoint(dw[query])
  for arm,z in features.items():
   proto=unit(z[reg].mean(1));cs=dot(z[cal],proto);qs=dot(z[query],proto)
   for backend,cc,qq in [('cosine',cs,qs),('margin',margin(cs),margin(qs))]:
    tau=np.array([(np.quantile(cc[du[cal]==uid,uid-1],.1)+np.quantile(cc[du[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)]);tauerr=max(tauerr,float(abs(tau-lock[f'tau_{fold}_{arm}_{backend}']).max()));saved=np.load(PRIVATE/f'scores_{fold}_{arm}_{backend}_private.npz');assert np.array_equal(saved['indices'],ii[query]);scoreerr=max(scoreerr,float(abs(saved['scores']-qq).max()))
    for r in drows['per_fold_word_user']:
     if (r['fold'],r['arm'],r['backend'])!=(fold,arm,backend):continue
     uid=r['user'];metrics=independent_metrics(du[query]==uid,qq[:,uid-1],tau[uid-1]);metricerr=max(metricerr,max(abs(r[k]-v) for k,v in metrics.items()));fieldcount+=len(metrics)
 assert featureerr<1e-7 and scoreerr<1e-10 and tauerr<1e-10 and metricerr<1e-10
 for row in drows['summary']:
  rr=[r for r in drows['per_fold_word_user'] if r['arm']==row['arm'] and r['backend']==row['backend']]
  for k in ['EER','HTER','FAR','FRR','AUC']:assert abs(row[k]-np.mean([r[k] for r in rr]))<1e-12
 look={r['arm']:r for r in drows['summary'] if r['backend']=='margin'};expected_gate=all(look['E2']['EER']<=look[k]['EER']-(0 if k=='E5' else .001) and look['E2']['HTER']<=look[k]['HTER'] for k in ['E0','E1','E3','E4','E5'])
 assert expected_gate==json.loads((OUT/'development_gate_public.json').read_text())['passed']
 report=dict(status='PASS',prototype_scalar_checks=checks,prototype_max_error=maximum,feature_replay_max_error=featureerr,score_replay_max_error=scoreerr,threshold_replay_max_error=tauerr,independent_metric_fields=fieldcount,metric_max_error=metricerr,matched_initializations_and_batches=True,all_users_retained=True,prototype_leavewordout_verified=True,query_Audio_reads=0,formal_query_scores_read=0)
 (OUT/'verification_public.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)
if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
