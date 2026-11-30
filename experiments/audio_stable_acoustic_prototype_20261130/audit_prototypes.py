"""Word-balanced prototype stability audit; private vectors stay local."""
import sys,json,hashlib,itertools
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_predictability_gated_residual_20261130'))
from context import SOURCE,CACHE,OPT,FOLDS,sha,digest
from objective import grouped_huber
OUT=ROOT/'outputs/vr261130_audio_stable_acoustic_prototype'
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/stable_acoustic_prototype_20261130'
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def prototypes(target,user,word,valid,words):
 means=np.stack([[target[(user==uid)&(word==w)&valid].mean(0) for w in words] for uid in range(1,11)])
 assert np.isfinite(means).all()
 return means.mean(1),means
def main():
 OUT.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(parents=True,exist_ok=True)
 spec=dict(plan_commit='6c99bb469d7107c9ff340307582a73d8b2058a36',source_sha256=sha(SOURCE/'acc_private.npz'),acoustic_sha256=sha(CACHE/'acoustic_features_private.npz'),fit_words=OPT,folds=FOLDS,seed=42,stage_A='wordbalanced8train4held;39dimensions;500stepMLP192->64GELU->39;identityandwithinwordtargetpermutationcontrols',gate='alluserscovered;nonzero finiteprototypes;heldmeanTop1>=.30 and greaterthan identitypermutation',stage_B='frozen12wordACC192+trainableCNN128->64GELU->39;gamma.5;CEscale16+.1SupCon+.1Huber7/32;1000steps;E0..E6;seed42first',development_gate='E2EER<=eachE0/E1/E3/E4-.001,HTER<=each;E2EER/HTER<=E5;then43/44only',formal_query_scores_read=0)
 p=OUT/'protocol_public.json'
 if p.exists():assert json.loads(p.read_text())==spec
 else:p.write_text(json.dumps(spec,indent=2),encoding='utf-8')
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];a=np.load(CACHE/'acoustic_features_private.npz');assert np.array_equal(a['indices'],fit);raw=a['features'];valid=a['valid'];ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings'];rows=[];foldrows=[];readout=[]
 for fold,held in enumerate(FOLDS):
  trainwords=[v for v in OPT if v not in held];train=np.isin(w,trainwords);ok=valid&train;mean=raw[ok].astype('float64').mean(0);std=np.maximum(raw[ok].astype('float64').std(0),1e-6);t=(np.where(np.isfinite(raw),raw,mean)-mean)/std
  proto,means=prototypes(t,u,w,valid,trainwords);test,tm=prototypes(t,u,w,valid,held);loo=(means.sum(1)[:,None,:]-means)/(len(trainwords)-1)
  rng=np.random.default_rng(42+fold);perm=rng.permutation(10)
  while np.any(perm==np.arange(10)):perm=rng.permutation(10)
  wrong=t.copy()
  for word in trainwords:
   ii=np.flatnonzero((w==word)&valid);from scipy.optimize import linear_sum_assignment
   allowed=u[ii,None]!=u[ii][None,:];r,c=linear_sum_assignment(np.where(allowed,rng.random(allowed.shape),np.inf));wrong[ii[r]]=t[ii[c]]
  wrongproto,_=prototypes(wrong,u,w,valid,trainwords)
  for name,sl in [('all39',slice(None)),('pitch7',slice(0,7)),('lowfreq32',slice(7,None))]:
   for kind,q,wordid in [('heldmean',test,-1)]+[('heldword',tm[:,j],word) for j,word in enumerate(held)]:
    scores=unit(q[:,sl])@unit(proto[:,sl]).T;bad=unit(q[:,sl])@unit(wrongproto[:,sl]).T
    for uid in range(10):
     best=np.isclose(scores[uid],scores[uid].max(),rtol=0,atol=1e-10);wrongbest=np.isclose(bad[uid],bad[uid].max(),rtol=0,atol=1e-10);permuted=scores[uid,perm];pb=np.isclose(permuted,permuted.max(),rtol=0,atol=1e-10)
     rows.append(dict(fold=fold,user=uid+1,group=name,kind=kind,word=wordid,top1=float(best[uid]/best.sum()),identity_permuted_top1=float(pb[uid]/pb.sum()),withinword_target_permuted_top1=float(wrongbest[uid]/wrongbest.sum()),genuine_similarity=float(scores[uid,uid]),impostor_similarity=float(np.delete(scores[uid],uid).mean()),genuine_squared_distance=float(np.mean((q[uid,sl]-proto[uid,sl])**2))))
  foldrows.append(dict(fold=fold,rank=int(np.linalg.matrix_rank(proto)),centered_rank=int(np.linalg.matrix_rank(proto-proto.mean(0))),singular_values=np.linalg.svd(proto,compute_uv=False).tolist(),prototype_variance=float(proto.var()),word_mean_variance=float(means.var(1).mean()),withinword_variance=float(np.mean([t[(u==uid)&(w==word)&valid].var(0).mean() for uid in range(1,11) for word in trainwords])),leaveonewordout_mean_cosine=float(np.mean(np.sum(unit(loo)*unit(proto)[:,None,:],axis=-1))),centered_word_diagnostic_max_error=float(abs((means-means.mean(0)[None,:,:]).mean(1)-(proto-proto.mean(0))).max()),all_train_user_word_covered=True,train_valid_windows=int(ok.sum())))
  # Same frozen reference, fixed 500-step MLP: closed-set identity shortcut diagnostic.
  torch.manual_seed(42);head=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,39));opt=torch.optim.AdamW(head.parameters(),lr=.0003,weight_decay=.01);br=np.random.default_rng(42+fold+40000);x=torch.tensor(ref[fold]);targets=torch.tensor(proto[u-1],dtype=torch.float32)
  for step in range(500):
   ww=br.choice(trainwords,2,replace=False);ii=np.array([j for uid in range(1,11) for word in ww for j in br.choice(np.flatnonzero((u==uid)&(w==word)),2,replace=False)]);opt.zero_grad();pred=head(x[ii]);loss=grouped_huber(pred,targets[ii],torch.ones(40,dtype=torch.bool));loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step()
  head.eval()
  with torch.inference_mode():pred=head(x).numpy()
  readout.append(dict(fold=fold,train_MSE=float(np.mean((pred[train]-proto[u[train]-1])**2)),held_MSE_to_train_prototype=float(np.mean((pred[~train]-proto[u[~train]-1])**2)),held_MSE_to_true_window=float(np.mean((pred[~train&valid]-t[~train&valid])**2)),steps=500,identity_shortcut_diagnostic=True))
  torch.save(head.state_dict(),PRIVATE/f'readout_fold{fold}_private.pt');np.savez_compressed(PRIVATE/f'prototype_fold{fold}_private.npz',prototype=proto,means=means,leaveonewordout=loo,mean=mean,std=std,indices=fit,train_indices=fit[train],held_indices=fit[~train],identity_permutation=perm)
  print('PROTOTYPE_FOLD_COMPLETE',fold,flush=True)
 rr=[r for r in rows if r['group']=='all39' and r['kind']=='heldmean'];top=float(np.mean([r['top1'] for r in rr]));null=float(np.mean([r['identity_permuted_top1'] for r in rr]));passed=top>=.3 and top>null and all(r['prototype_variance']>0 for r in foldrows)
 diff=np.array([np.mean([r['top1']-r['identity_permuted_top1'] for r in rr if r['user']==uid]) for uid in range(1,11)]);draw=np.random.default_rng(42).integers(0,10,(10000,10));signs=np.array(list(itertools.product([-1,1],repeat=10)))
 result=dict(status='COMPLETE_STAGE_A',top1=top,identity_permuted_top1=null,random_expectation=.1,per_fold_user_word=rows,fold_diagnostics=foldrows,readout_diagnostics=readout,user_cluster_difference_95CI=np.quantile(diff[draw].mean(1),[.025,.975]).tolist(),exact_signflip_p=float(np.mean(abs((signs*diff).mean(1))>=abs(diff.mean())-1e-12)),training_seeds=1,word_folds=3,query_Audio_reads=0,formal_query_scores_read=0)
 (OUT/'prototype_audit_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8');(OUT/'prototype_gate_public.json').write_text(json.dumps(dict(passed=passed,top1=top,identity_permutation=null,minimum_top1=.3,stage_B_allowed=passed),indent=2),encoding='utf-8');print('PROTOTYPE_GATE',passed,top,null,flush=True)
if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):main()
