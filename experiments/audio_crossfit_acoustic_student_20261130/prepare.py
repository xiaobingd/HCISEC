import json,hashlib,argparse
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from context import ROOT,SOURCE,PRIVATE,OUT,CACHE,AUDIT,OPT,lock,sha,digest
from objective import candidate_pool,select_negatives

def run(seed=42):
 spec=lock();verified=json.loads((AUDIT/'verification_public.json').read_text());assert verified['status']=='PASS'
 with np.load(CACHE/'candidate_instances_private.npz') as ar:c={k:ar[k] for k in ar.files}
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];reverse=np.full(len(d['user']),-1);reverse[fit]=np.arange(len(fit))
 if seed!=42:
  folds=json.loads((AUDIT/'protocol_public.json').read_text())['heldout_training_word_folds'];br=np.random.default_rng(seed+9000);pr=np.random.default_rng(seed+9500);tr=np.random.default_rng(seed+9600);bb=[];pp=[];tt=[];ff=[]
  for step in range(1000):
   fold=step%3;order=br.permutation(folds[fold]);ii=np.array([j for uid in range(1,11) for word in order for j in br.choice(np.flatnonzero((u==uid)&(w==word)),2,replace=False)])
   bb.append(fit[ii]);ff.append(fold);pp.append([pr.choice(np.flatnonzero((u[ii]==u[ii][i])&(w[ii]!=w[ii][i]))) for i in range(80)]);tt.append(np.stack([tr.permutation(80) for _ in range(80)]))
  c=dict(batches=np.array(bb),positive=np.array(pp),tie_order=np.array(tt),fold=np.array(ff))
 a=np.load(CACHE/'acoustic_features_private.npz');valid=a['valid'];raw=a['features'];rng=np.random.default_rng(seed+14000);donor=np.arange(len(fit))
 for word in OPT:
  ii=np.flatnonzero((w==word)&valid);allowed=u[ii,None]!=u[ii][None,:];row,col=linear_sum_assignment(np.where(allowed,rng.random(allowed.shape),np.inf));assert np.isfinite(np.where(allowed,0,np.inf)[row,col]).all();donor[ii[row]]=ii[col]
 assert np.array_equal(np.sort(donor),np.arange(len(fit))) and np.all(w[donor]==w) and np.all(u[donor][valid]!=u[valid]) and np.array_equal(valid[donor],valid)
 np.savez_compressed(PRIVATE/f'sampling_development_{seed}_private.npz',batches=c['batches'],positive=c['positive'],tie_order=c['tie_order'])
 ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings'];zs={};ctcs={};ctc=np.load(ROOT/'outputs/vr261119_10x40_raw_acc/phonetic_aware_contrastive_v2_20261130/descriptors_development_private.npz')['audio']
 for fold in range(3):
  p=np.load(CACHE/f'preprocessing_fold{fold}_private.npz');filled=np.where(np.isfinite(raw),raw,p['acoustic39_median']);z=(filled-p['acoustic39_mean'])/p['acoustic39_std'];z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12);zs[fold]=z
  cz=(ctc-p['CTC391_mean'])/p['CTC391_std'];cz/=np.maximum(np.linalg.norm(cz,axis=1,keepdims=True),1e-12);ctcs[fold]=cz
 out={};hardall=[];masks=[]
 for arm in ['B1','B2','B3','B4']:out[arm+'_negative']=np.zeros((1000,80,8),dtype='uint8');out[arm+'_keep']=np.zeros((1000,80,8),dtype=bool)
 for step,globalidx in enumerate(c['batches']):
  fold=int(c['fold'][step]);ii=reverse[globalidx].astype(int);assert (ii>=0).all();e=ref[fold][ii];pool=candidate_pool(torch.tensor(u[ii]),torch.tensor(w[ii]),torch.tensor(valid[ii]));tie=torch.tensor(c['tie_order'][step]);hard,hm=select_negatives(torch.tensor(e@e.T),pool,tie,16);shared=torch.zeros_like(pool);shared.scatter_(1,hard,hm)
  hardall.append(hard.numpy());masks.append(hm.numpy())
  for arm,key in [('B1','ACC'),('B2','CTC391'),('B3','acoustic39')]:
   rank=e@e.T if arm=='B1' else (ctcs[fold][ii]@ctcs[fold][ii].T if arm=='B2' else zs[fold][ii]@zs[fold][ii].T)
   neg,keep=select_negatives(torch.tensor(rank),shared,tie,8);out[arm+'_negative'][step]=neg.numpy();out[arm+'_keep'][step]=keep.numpy()
   if seed==42:assert np.array_equal(out[arm+'_negative'][step][out[arm+'_keep'][step]],c[key][step][out[arm+'_keep'][step]])
   assert (shared.gather(1,torch.tensor(out[arm+'_negative'][step].astype('int64')))|~torch.tensor(out[arm+'_keep'][step])).all()
  z=zs[fold][donor[ii]];neg,keep=select_negatives(torch.tensor(z@z.T),shared,tie,8);out['B4_negative'][step]=neg.numpy();out['B4_keep'][step]=keep.numpy()
 np.savez_compressed(PRIVATE/f'selections_development_{seed}_private.npz',**out,donor=donor)
 hardhash=hashlib.sha256(np.stack(hardall).tobytes()+np.stack(masks).tobytes()).hexdigest()
 gate=dict(passed=True,seed=seed,stop_reasons=[],private_selection_cache_sha256=sha(PRIVATE/f'selections_development_{seed}_private.npz'),shared_hard16_sha256=hardhash,
  reference_checkpoint_sha256=digest(json.loads((AUDIT/'candidate_audit_public.json').read_text())['reference_checkpoint_sha256']),protocol_sha256=digest(spec),
  actual_reference_count=3,B4_same_word=True,B4_different_user_on_valid_rows=True,B4_invalid_rows_fixed=True,query_Audio_reads=0)
 (OUT/f'candidate_gate_seed{seed}_public.json').write_text(json.dumps(gate,indent=2));(OUT/'teacher_audit_public.json').write_text(json.dumps(dict(status='PASS',protocol_sha256=digest(spec),source_audit_sha256=sha(AUDIT/'verification_public.json'),feature='acoustic39,not CTCprobabilities forB3',query_Audio_reads=0),indent=2))
 print('STUDENT_PREPARATION_COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);args=p.parse_args();torch.set_num_threads(4);run(args.seed)
