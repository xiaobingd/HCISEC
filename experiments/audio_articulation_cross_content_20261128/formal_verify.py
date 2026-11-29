"""Independent metrics and15-model registration/calibration/query replay. No Audio opened."""
import json,hashlib,platform,os
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from formal_evaluate import inputs,load_model,embed,SEEDS,ARMS,PRIVATE,OUT,SOURCE,sha,protocol,digest,FAMILIES,METRICS,normalize
from verify import independent_metrics
from train_development import tensor_hash

def run():
 result=json.loads((OUT/'formal_results_public.json').read_text(encoding='utf-8'))
 public=json.loads((OUT/'formal_threshold_lock_public.json').read_text(encoding='utf-8'))
 phase=json.loads((OUT/'formal_query_phase_public.json').read_text(encoding='utf-8'))
 assert phase['started_unix']>=public['locked_unix'] and public['query_scores_computed_before_lock']==0
 assert sha(PRIVATE/'threshold_lock_private.npz')==public['lock_sha256']
 data,x,valid=inputs();u,w=data['user'],data['word'];lock=np.load(PRIVATE/'threshold_lock_private.npz')
 assert result['protocol_sha256']==public['protocol_sha256']==digest(protocol())
 reg=lock['registration_indices'];cal=lock['calibration_indices'];rows=result['per_seed_user'];wordrows=result['per_seed_word_user']
 assert len(rows)==450 and len(wordrows)==2250
 errors=[];replay=[];models=0
 reference=json.loads((OUT.parent/'vr261127_audio_phonetic_cross_content/results_public.json').read_text(encoding='utf-8'))
 ref_lookup={(r['seed'],r['family'],r['user']):r for r in reference['per_seed_user'] if r['arm']=='T0'}
 baseline_errors=[]
 for seed in SEEDS:
  base_saved=torch.load(SOURCE/f'final_{seed}_T0_private.pt',weights_only=True)
  initial_hash=[];batch_hash=[]
  for arm in ARMS:
   model,saved,path=load_model(seed,arm);assert sha(path)==public['checkpoint_sha256'][models]
   if arm!='A0':
    assert all(torch.equal(v,base_saved['model'][k]) for k,v in model.base.state_dict().items())
    assert saved['base_sha256']==tensor_hash(base_saved['model'])
    initial_hash.append(saved['initial_sha256']);batch_hash.append(saved['batch_sha256'])
   scache=np.load(PRIVATE/f'query_scores_{seed}_{arm}_private.npz');qi=scache['indices'];stored=scache['scores']
   assert len(qi)==913 and not np.isin(qi,reg).any() and not np.isin(qi,cal).any()
   z,_=embed(model,x,valid,qi,arm);zr,_=embed(model,x,valid,reg.ravel(),arm);zc,_=embed(model,x,valid,cal,arm)
   proto=normalize(zr.reshape(10,12,zr.shape[-1]).mean(1));score=z@proto.T;cs=zc@proto.T
   tau=np.array([(np.quantile(cs[u[cal]==uid,uid-1],.1)+np.quantile(cs[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
   score_error=float(abs(score-stored).max());tau_error=float(abs(tau-lock['thresholds'][models]).max())
   assert score_error<1e-7 and tau_error<1e-7
   for rr in [rows,wordrows,result['per_seed_all_query_user']]:
    for row in rr:
     if row['seed']!=seed or row['arm']!=arm:continue
     keep=(w[qi]==row['word']) if 'word' in row else (np.ones(len(qi),dtype=bool) if row['family']=='all_queries' else np.isin(w[qi],FAMILIES[row['family']]))
     uid=row['user']
     independent=independent_metrics(u[qi][keep]==uid,stored[keep,uid-1],tau[uid-1])
     errors.extend(abs(row[k]-independent[k]) for k in METRICS)
     if arm=='A0' and 'word' not in row and row['family']!='all_queries':
      ref=ref_lookup[(seed,row['family'],uid)];baseline_errors.extend(abs(row[k]-ref[k]) for k in METRICS)
   replay.append(dict(seed=seed,arm=arm,score_max_absolute_error=score_error,threshold_max_absolute_error=tau_error,query_windows=913,registration_windows=120))
   models+=1;print('FORMAL_VERIFIED',seed,arm,flush=True)
  assert len(set(initial_hash))==1 and len(set(batch_hash))==1,'complements must match init/batches'
 assert max(errors)<1e-10 and max(baseline_errors)<1e-8
 # Reuse verified immutable source interval audit; do not reopen private queryAudio.
 old=json.loads((OUT.parent/'vr261127_audio_phonetic_cross_content/verification_public.json').read_text(encoding='utf-8'))
 assert old['data']['raw_acc_SHA256']==sha(SOURCE/'acc_private.npz') and old['data']['nonoverlap']
 verification=dict(status='PASS',models=15,metric_fields_checked=len(errors),independent_metric_max_absolute_error=max(errors),
  original_A0_metric_max_absolute_error=max(baseline_errors),all_base_checkpoints_unchanged=True,identical_initializations_and_batches_per_seed=True,
  registration_K=12,query_windows=913,thresholds_locked_before_queries=150,all_scores_and_thresholds_replayed=True,replay=replay,
  source_nonoverlap_audit_reused=True,source_data_sha256=sha(SOURCE/'acc_private.npz'),source_verification_sha256=sha(OUT.parent/'vr261127_audio_phonetic_cross_content/verification_public.json'),
  protocol_sha256=digest(protocol()),no_query_Audio_reads=True,
  runtime=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,logical_processors=os.cpu_count(),torch_threads=torch.get_num_threads(),device='cpu'))
 (OUT/'formal_verification_public.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
 print('FORMAL_INDEPENDENT_VERIFICATION_PASS',len(errors),max(errors),flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
