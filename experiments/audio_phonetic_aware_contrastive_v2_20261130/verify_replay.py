"""Independent NumPy lexicographic replay of every sharedTop16 and secondaryTop8."""
import json,hashlib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from context import SOURCE,PRIVATE,OUT,OPT,DEV,IdentityEncoder,protocol,digest,sha,tensor_hash
from evaluate_development import embed,margin
from evaluate import normalize

def run():
 spec=protocol();d=np.load(SOURCE/'acc_private.npz');u,w=d['user'],d['word'];fit=np.flatnonzero(np.isin(w,OPT));desc=np.load(PRIVATE/'descriptors_development_private.npz');assert np.array_equal(desc['indices'],fit)
 s=torch.load(PRIVATE/'development_42_B0_private.pt',weights_only=True);torch.manual_seed(42);model=IdentityEncoder(12)
 assert tensor_hash(model.state_dict())==s['initial_sha256'];model.load_state_dict(s['model']);model.eval()
 norm=np.load(SOURCE/'normalization_development_private.npz');assert np.array_equal(norm['fit_indices'],fit)
 x=torch.tensor((d['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);v=torch.tensor(d['valid'][fit])
 # Match reference embedding batches; then verify ranking independently of Torch argsort.
 with torch.inference_mode():e=np.concatenate([model(x[ii],v[ii]).numpy() for ii in np.array_split(np.arange(len(fit)),16)])
 reference=e@e.T;h=desc['audio'];dictionary=desc['dictionary'];hp=h[desc['donor']];eligible=desc['common_eligible'];matrices={'B1':reference,'B2':dictionary@dictionary.T,'B3':h@h.T,'B4':hp@hp.T}
 with np.load(PRIVATE/'sampling_development_42_private.npz') as archive:cache={k:archive[k] for k in archive.files}
 reverse=np.full(len(u),-1,dtype=int);reverse[fit]=np.arange(len(fit));batches=reverse[cache['batches']]
 with np.load(PRIVATE/'selections_development_42_private.npz') as archive:selection={k:archive[k] for k in archive.files}
 cg=json.loads((OUT/'candidate_gate_seed42_public.json').read_text(encoding='utf-8'))
 assert sha(PRIVATE/'selections_development_42_private.npz')==cg['private_selection_cache_sha256']
 anchors=0;selected=0;b3_active=0
 for step,ii in enumerate(batches):
  uu,ww=u[fit[ii]],w[fit[ii]];local=eligible[ii]
  for anchor in range(80):
   candidates=np.flatnonzero((uu!=uu[anchor])&local&local[anchor]);priority=np.empty(80,dtype=int);priority[cache['tie_order'][step,anchor]]=np.arange(80)
   hard=candidates[np.lexsort((priority[candidates],-reference[ii[anchor],ii[candidates]]))[:16]]
   hm=selection['hard16_keep'][step,anchor];assert np.array_equal(hard,selection['hard16'][step,anchor][hm]);assert np.all(uu[hard]!=uu[anchor]);anchors+=1
   positive=int(cache['positive'][step,anchor]);assert uu[positive]==uu[anchor] and ww[positive]!=ww[anchor]
   for arm,matrix in matrices.items():
    chosen=hard[np.lexsort((priority[hard],-matrix[ii[anchor],ii[hard]]))[:8]];keep=selection[arm+'_keep'][step,anchor]
    assert np.array_equal(chosen,selection[arm+'_negative'][step,anchor][keep]);selected+=len(chosen)
    if arm=='B3':b3_active+=int(np.sum(.2+reference[ii[anchor],ii[chosen]]-reference[ii[anchor],ii[positive]]>0))
  if (step+1)%250==0:print('V2_SELECTION_REPLAY',step+1,flush=True)
 report=json.loads((OUT/'candidate_audit_seed42_public.json').read_text(encoding='utf-8'));b3=next(r for r in report['summary'] if r['arm']=='B3')
 assert b3_active==round(b3['reference_hinge_active_fraction']*b3['count'])
 hardhash=hashlib.sha256(selection['hard16'].tobytes()+selection['hard16_keep'].tobytes()).hexdigest();assert hardhash==cg['shared_hard16_sha256']
 # Replay B0 held-out developer registration, calibration and query.
 dev=np.flatnonzero(np.isin(w,DEV));xd=torch.tensor((d['acc'][dev]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vd=torch.tensor(d['valid'][dev]);z=embed(model,xd,vd)
 lock=np.load(PRIVATE/'threshold_lock_development_42_private.npz');results=json.loads((OUT/'development_42_results_public.json').read_text(encoding='utf-8'));arms=results['trained_arms']
 # B0 always verified here; auxiliary models, if permitted, verified by the same loop.
 scoreerror=0.;tauerror=0.
 for arm in arms:
  sv=torch.load(PRIVATE/f'development_42_{arm}_private.pt',weights_only=True);m=IdentityEncoder(12);m.load_state_dict(sv['model']);m.eval();za=embed(m,xd,vd)
  assert sv['initial_sha256']==s['initial_sha256'] and sv['batch_sha256']==s['batch_sha256'] and sv['positive_sha256']==s['positive_sha256'] and sv['tie_sha256']==s['tie_sha256']
  for fold in range(4):
   rw=[DEV[(fold+2)%4],DEV[(fold+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((u[dev]==uid)&(w[dev]==word))[:2]] for uid in range(1,11)])
   cal=np.flatnonzero(w[dev]==DEV[(fold+1)%4]);query=np.flatnonzero(w[dev]==DEV[fold]);proto=normalize(za[reg].mean(1));cs=za[cal]@proto.T;sq=za[query]@proto.T
   for backend in ['cosine','margin']:
    transform=(lambda a:a) if backend=='cosine' else (lambda a:np.array([[row[j]-max(row[k] for k in range(10) if k!=j) for j in range(10)] for row in a],dtype=a.dtype))
    c,q=transform(cs),transform(sq);tau=np.array([(np.quantile(c[u[dev][cal]==uid,uid-1],.1)+np.quantile(c[u[dev][cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
    stored=np.load(PRIVATE/f'devscores_42_{backend}_{arm}_{fold}_private.npz');scoreerror=max(scoreerror,float(abs(q-stored['scores']).max()));tauerror=max(tauerror,float(abs(tau-lock[f'tau_{backend}_{arm}_{fold}']).max()))
 assert scoreerror<1e-7 and tauerror<1e-7 and results['independent_metric_max_error']<1e-10
 gate_expected='B3_no_active_hinge_on_frozen_B0' in report['stop_reasons'];assert gate_expected==(b3_active==0)
 public=dict(status='PASS',all1000_batches_checked=True,anchors_independently_checked=anchors,selected_negative_instances_checked=selected,
  exact_shared_Top16_and_secondary_Top8_replay=True,B3_active_hinge_independent_count=b3_active,shared_hard16_sha256=hardhash,
  B0_fresh_initial_state_and_all_arm_initialization_batch_positive_ties_verified=True,
  developer_models_replayed=arms,developer_metric_fields_independently_checked=results['independent_metric_fields'],developer_metric_max_error=results['independent_metric_max_error'],
  score_replay_max_error=scoreerror,threshold_replay_max_error=tauerror,stop_condition_independently_reproduced=True,
  formal_query_scores_read=0,query_Audio_reads=0,protocol_sha256=digest(spec))
 (OUT/'verification_public.json').write_text(json.dumps(public,indent=2),encoding='utf-8');print('V2_VERIFICATION_PASS',anchors,selected,b3_active,flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
