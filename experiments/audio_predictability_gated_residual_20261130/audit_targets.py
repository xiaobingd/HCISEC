import json
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from context import SOURCE,PRIVATE,OUT,CACHE,AUDIT,OPT,FOLDS,lock,sha,digest

def run():
 spec=lock();old=json.loads((AUDIT/'verification_public.json').read_text());assert old['status']=='PASS'
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];a=np.load(CACHE/'acoustic_features_private.npz');assert np.array_equal(a['indices'],fit)
 raw=a['features'];valid=a['valid'];assert np.isfinite(raw[valid]).all();ref=np.load(CACHE/'reference_embeddings_private.npz');assert np.array_equal(ref['indices'],fit)
 rows=[]
 for fold,held in enumerate(FOLDS):
  train=~np.isin(w,held);mask=valid&train
  # A singleton cannot support the within-person/word negative control: mask it for every predictor.
  excluded=0
  for uid in range(1,11):
   for word in OPT:
    ii=np.flatnonzero(mask&(u==uid)&(w==word))
    if len(ii)==1:mask[ii]=False;excluded+=1
  rr=raw[mask].astype('float64');median=np.median(rr,axis=0);mean=rr.mean(0);std=np.maximum(rr.std(0),1e-6);target=((np.where(np.isfinite(raw),raw,median)-mean)/std).astype('float32')
  rng=np.random.default_rng(42+fold*100+30000);p4=np.arange(len(fit),dtype='int64');p5=p4.copy()
  for word in OPT:
   ii=np.flatnonzero(mask&(w==word))
   if not len(ii):continue
   allowed=u[ii,None]!=u[ii][None,:];r,c=linear_sum_assignment(np.where(allowed,rng.random(allowed.shape),np.inf));p4[ii[r]]=ii[c]
  for uid in range(1,11):
   for word in OPT:
    ii=np.flatnonzero(mask&(u==uid)&(w==word))
    if len(ii):order=rng.permutation(ii);p5[order]=np.roll(order,1)
  assert np.array_equal(np.sort(p4[mask]),np.flatnonzero(mask)) and np.array_equal(np.sort(p5[mask]),np.flatnonzero(mask))
  assert np.all(u[p4[mask]]!=u[mask]) and np.all(w[p4[mask]]==w[mask]) and np.all(p5[mask]!=np.flatnonzero(mask)) and np.all(u[p5[mask]]==u[mask]) and np.all(w[p5[mask]]==w[mask])
  assert np.all(p4[~mask]==np.flatnonzero(~mask)) and np.all(p5[~mask]==np.flatnonzero(~mask))
  saved=torch.load(CACHE/f'reference_fold{fold}_private.pt',weights_only=True);assert saved['steps']==1000 and saved['seed']==42 and saved['heldout_words']==held and not set(saved['fit_words'])&set(held)
  norm=np.load(CACHE/f'normalization_fold{fold}_private.npz');assert np.array_equal(norm['fit_indices'],fit[train])
  br=np.random.default_rng(42+fold*100+31000);batches=[]
  for step in range(500):
   words=br.choice(np.array(OPT)[~np.isin(OPT,held)],2,replace=False);ii=np.array([j for uid in range(1,11) for word in words for j in br.choice(np.flatnonzero((u==uid)&(w==word)),2,replace=False)],dtype='int64');assert train[ii].all();batches.append(ii)
  path=PRIVATE/f'targets_fold{fold}_private.npz';np.savez_compressed(path,indices=fit,train_indices=fit[train],heldout_indices=fit[~train],target=target,valid=valid,mask=mask,mean=mean,std=std,median=median,P4_donor=p4,P5_donor=p5,batches=np.stack(batches))
  rows.append(dict(fold=fold,train_words=saved['fit_words'],heldout_words=held,training_windows=int(train.sum()),valid_training_targets=int(mask.sum()),valid_heldout_targets=int((valid&~train).sum()),excluded_singletons_common_mask=excluded,eachuser_train_valid=[int((mask&(u==uid)).sum()) for uid in range(1,11)],eachuser_heldout_valid=[int((valid&~train&(u==uid)).sum()) for uid in range(1,11)],target_cache_sha256=sha(path),reference_sha256=sha(CACHE/f'reference_fold{fold}_private.pt'),normalization_sha256=sha(CACHE/f'normalization_fold{fold}_private.npz'),P4_sameword_differentuser_bijection=True,P5_sameusersameword_derangement=True))
 report=dict(status='PASS',protocol_sha256=digest(spec),windows=621,valid_targets=int(valid.sum()),folds=rows,query_Audio_reads=0,formal_query_scores_read=0,all_authentication_windows_retained=True)
 (OUT/'target_audit_public.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('TARGET_AUDIT_PASS',flush=True)

if __name__=='__main__':run()
