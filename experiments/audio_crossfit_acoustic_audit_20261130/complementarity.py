"""Exploratory error complementarity; queryAudio here is original training Audio only."""
import json,itertools
import numpy as np
from study import SOURCE,PRIVATE,OUT,OPT,digest

def run():
 spec=dict(status='LOCKED_BEFORE_PER_QUERY_ERROR_ANALYSIS',primary_feature='acoustic39',control='CTC391',score='rawcosine strict winner margin>1e-6',
  question='Audio separates correctidentity among ACCreference top1errors?',
  null='1000 global registered-identity column permutations;preserve word/tasks/template/query scores;no model tuning',
  bootstrap='10000 usercluster resamples;errorconditional ratio of totalcounts',scope='original12fitword Audio-only diagnostic,not deployable Audioqueryfusion or transfer proof')
 p=OUT/'complementarity_protocol_public.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==spec
 else:p.write_text(json.dumps(spec,indent=2),encoding='utf-8')
 data=np.load(SOURCE/'acc_private.npz');results={};rng=np.random.default_rng(42+12000);perms=np.stack([rng.permutation(10) for _ in range(1000)]);per_user=[]
 for feature in ['acoustic39','CTC391']:
  error=np.zeros(10,dtype=int);corrected=np.zeros(10,dtype=int);total=np.zeros(10,dtype=int);null_count=np.zeros((1000,10),dtype=int);ties=np.zeros(10,dtype=int)
  for fold in range(3):
   for rotation in range(4):
    acc=np.load(PRIVATE/f'scores_{fold}_{rotation}_ACC192_cosine_private.npz');audio=np.load(PRIVATE/f'scores_{fold}_{rotation}_{feature}_cosine_private.npz')
    assert np.array_equal(acc['indices'],audio['indices']);y=data['user'][acc['indices']]-1;a=acc['scores'];s=audio['scores'];assert np.isin(data['word'][acc['indices']],OPT).all()
    other=a.copy();other[np.arange(len(a)),y]=-np.inf;wrong=a[np.arange(len(a)),y]-other.max(1)<=1e-6
    ao=s.copy();ao[np.arange(len(s)),y]=-np.inf;win=s[np.arange(len(s)),y]-ao.max(1)>1e-6
    for uid in range(10):
     keep=y==uid;hard=keep&wrong;error[uid]+=int(hard.sum());corrected[uid]+=int((hard&win).sum());total[uid]+=int(keep.sum())
     ties[uid]+=int((keep&(abs(s[np.arange(len(s)),y]-ao.max(1))<=1e-6)).sum())
     ss=s[hard]
     if len(ss):
      targets=perms[:,uid];v=ss[:,targets].T;maxother=np.where(np.arange(10)[None,None,:]==targets[:,None,None],-np.inf,ss[None,:,:]).max(2)
      null_count[:,uid]+=(v-maxother>1e-6).sum(1)
  assert total.sum()==621
  rate=float(corrected.sum()/max(error.sum(),1));null_rate=null_count.sum(1)/max(error.sum(),1);draw=np.random.default_rng(42+13000).integers(0,10,(10000,10));br=corrected[draw].sum(1)/np.maximum(error[draw].sum(1),1)
  results[feature]=dict(ACC_rank_errors=int(error.sum()),Audio_strictly_correct_on_ACC_errors=int(corrected.sum()),conditional_correction_rate=rate,
   usercluster_95CI=np.quantile(br,[.025,.975]).tolist(),identity_permutation_null_mean=float(null_rate.mean()),identity_permutation_p=float((1+np.sum(null_rate>=rate-1e-12))/1001),
   original_training_windows=621,near_tie_windows=int(ties.sum()),null_permutations=1000)
  for uid in range(10):per_user.append(dict(feature=feature,user=uid+1,windows=int(total[uid]),ACC_rank_errors=int(error[uid]),Audio_corrects=int(corrected[uid]),
   correction_rate=float(corrected[uid]/error[uid]) if error[uid] else None,Audio_near_ties=int(ties[uid])))
 result=dict(status='COMPLETE_EXPLORATORY_DIAGNOSTIC',summary=results,per_user=per_user,protocol_sha256=digest(spec),
  actual_ACC_authentication_improvement_tested=False,query_Audio_only_original_training_words=True,formal_query_Audio_reads=0,
  interpretation='complementary Audio identity decisions can exist without being inferable fromACC;not a studentdistillation result')
 (OUT/'complementarity_results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('COMPLEMENTARITY',json.dumps(results),flush=True)

if __name__=='__main__':run()
