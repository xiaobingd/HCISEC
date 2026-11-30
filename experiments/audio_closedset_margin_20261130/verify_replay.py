"""Second15-model calibration/query replay using direct-loop competitor subtraction."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from run import OUT,PRIVATE,OLDPRIVATE,inputs,load_model,embed,SEEDS,ARMS,sha,spec,digest

def direct(s):
 return np.array([[row[j]-max(row[k] for k in range(10) if k!=j) for j in range(10)] for row in s],dtype=s.dtype)

def run():
 data,x,valid=inputs();u=data['user'];lock=np.load(PRIVATE/'threshold_lock_private.npz');meta=json.loads((OUT/'threshold_lock_public.json').read_text(encoding='utf-8'))
 phase=json.loads((OUT/'query_phase_public.json').read_text(encoding='utf-8'));assert phase['started_unix']>=meta['locked_unix']
 assert meta['lock_sha256']==sha(PRIVATE/'threshold_lock_private.npz') and meta['protocol_sha256']==digest(spec())
 cal=lock['calibration_indices'];reg=lock['registration_indices'];assert reg.shape==(10,12) and len(set(reg.ravel()))==120
 oldlock=np.load(OLDPRIVATE/'threshold_lock_private.npz');scoreerr=0.;tauerr=0.;count=0
 for seed in SEEDS:
  for arm in ARMS:
   model,_,path=load_model(seed,arm);assert sha(path)==meta['checkpoint_sha256'][count]
   proto=lock[f'templates_{seed}_{arm}'];assert np.array_equal(proto,oldlock[f'templates_{seed}_{arm}'])
   zc,_=embed(model,x,valid,cal,arm);cs=direct(zc@proto.T)
   tau=np.array([(np.quantile(cs[u[cal]==uid,uid-1],.1)+np.quantile(cs[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
   cache=np.load(PRIVATE/f'scores_{seed}_{arm}_private.npz');qi=cache['indices'];assert len(qi)==913
   zq,_=embed(model,x,valid,qi,arm);sq=direct(zq@proto.T)
   scoreerr=max(scoreerr,float(abs(cache['scores']-sq).max()));tauerr=max(tauerr,float(abs(tau-lock['thresholds'][count]).max()))
   count+=1;print('MARGIN_REPLAY',seed,arm,flush=True)
 assert scoreerr<1e-7 and tauerr<1e-7
 v=json.loads((OUT/'verification_public.json').read_text(encoding='utf-8'));v.update(all15models_scores_and_thresholds_independently_replayed=True,
  replay_score_max_absolute_error=scoreerr,replay_threshold_max_absolute_error=tauerr,source_registration_templates_exactly_unchanged=True)
 (OUT/'verification_public.json').write_text(json.dumps(v,indent=2),encoding='utf-8')
 print('ALL_MARGIN_VERIFICATION_PASS',scoreerr,tauerr,flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
