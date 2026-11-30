"""Held-user/held-word template errors; no authentication thresholds or query Audio."""
import itertools,json,hashlib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from prepare import SOURCE,CACHE,PRIVATE,OUT,OPT,FOLDS,sha
from train_correction import read_audio,unit
from correction import Corrector
from statistics import paired

def run():
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];zall=np.load(CACHE/'reference_embeddings_private.npz')['embeddings'];raw5=np.load(PRIVATE/'ACC_statistics_private.npz');stat5=raw5['features'];valid5=raw5['valid'];rows=[];sorting=[];read_audit=[];references=[];normviolations=0
 for fold,held in enumerate(FOLDS):
  z=zall[fold].astype('float64');models={};scales={}
  for uid in range(1,11):
   prefix=f'f{fold}_u{uid:02}';meta=json.loads((OUT/f'{prefix}_training_public.json').read_text());assert meta['status']=='COMPLETE' and meta['training_user_excludes_target']
   with np.load(PRIVATE/f'{prefix}_episodes_private.npz') as cache:scales[uid]={k:cache[k] for k in ['training_pool','Audio_mean','Audio_std','ACC_mean','ACC_std']}
   pool=scales[uid]['training_pool'];assert np.all(u[pool]!=uid) and not np.isin(w[pool],held).any()
   models[uid]={}
   for arm in ['R1','R2','R3','R4','R5']:
    path=PRIVATE/f'{prefix}_{arm}_private.pt';s=torch.load(path,weights_only=True);assert s['target_user']==uid and s['fold']==fold and s['steps']==500;assert sha(path)==next(m['checkpoint_sha256'] for m in meta['models'] if m['arm']==arm);model=Corrector();model.load_state_dict(s['model']);model.eval();models[uid][arm]=model
  for task,sw in enumerate(itertools.combinations(held,2)):
   tw=[v for v in held if v not in sw];S=np.array([[j for word in sw for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)]);assert S.shape==(10,4);pool=S.ravel();ar,av=read_audio(pool);ar=ar.reshape(10,4,39);av=av.reshape(10,4);rng=np.random.default_rng(420000+fold*10+task);perm=rng.permutation(10)
   while np.any(perm==np.arange(10)):perm=rng.permutation(10)
   assert np.all(u[S[perm]]!=u[S]) and np.all(w[S[perm]]==w[S]);mask=av&av[perm]
   for j in [0,2]:mask[:,j:j+2]&=av[:,j:j+2].all(1)[:,None]
   read_audit.append(dict(fold=fold,task=task,source_words=list(sw),ACC_reference_only_words=tw,Audio_rows_read=40,Audio_indices_sha256=hashlib.sha256(pool.tobytes()).hexdigest(),common_Audio_valid=int(mask.sum()),R3_cyclic_reuse=0,R3_different_user_sameword=True,R4_only_enrollment_windows=True))
   T=np.stack([unit(np.stack([z[(u==uid)&(w==word)].mean(0) for word in tw]).mean(0)[None,:])[0] for uid in range(1,11)]);templates={'R0':unit(z[S].mean(1))};offset={'R0':np.zeros((10,192))}
   for arm in ['R1','R2','R3','R4','R5']:
    ps=[];dd=[]
    for uid in range(1,11):
     idx=uid-1;c=scales[uid]
     if arm=='R1':features=np.zeros((4,39));mm=np.zeros(4)
     elif arm=='R5':mm=valid5[S[idx]];features=np.where(mm[:,None],(stat5[S[idx]]-c['ACC_mean'])/c['ACC_std'],0)
     else:
      value=ar[idx] if arm=='R2' else (ar[perm[idx]] if arm=='R3' else ar[idx,[1,0,3,2]]);mm=mask[idx];features=np.where(mm[:,None],(value-c['Audio_mean'])/c['Audio_std'],0)
     with torch.inference_mode():p,delta,_=models[uid][arm](torch.tensor(z[S[idx]][None],dtype=torch.float32),torch.tensor(features[None],dtype=torch.float32),torch.tensor(mm[None],dtype=torch.float32))
     ps.append(p.numpy()[0]);dd.append(delta.numpy()[0])
    templates[arm]=np.stack(ps).astype('float64');offset[arm]=np.stack(dd).astype('float64');normviolations+=int((np.linalg.norm(offset[arm],axis=1)>.250001).sum())
   np.savez_compressed(PRIVATE/f'evaluation_f{fold}_task{task}_private.npz',S=S,T=T,Audio_identity_permutation=perm,Audio_common_mask=mask,**{arm+'_template':p for arm,p in templates.items()},**{arm+'_delta':v for arm,v in offset.items()})
   original_error=np.array([float(1-np.sum(templates['R0'][i]*T[i])) for i in range(10)])
   for arm,p in templates.items():
    for uid in range(1,11):
     idx=uid-1;error=float(1-np.sum(p[idx]*T[idx]));delta=offset[arm][idx];truth=T[idx]-templates['R0'][idx];cos=float(delta@truth/max(np.linalg.norm(delta)*np.linalg.norm(truth),1e-12));rows.append(dict(fold=fold,task=task,user=uid,arm=arm,template_error=error,original_error=float(original_error[idx]),error_reduction=float(original_error[idx]-error),offset_alignment=cos,offset_norm=float(np.linalg.norm(delta)),error_reduced=bool(error<original_error[idx]-1e-12)))
   q=np.flatnonzero(np.isin(w,tw));truth=u[q]-1;old=z[q]@templates['R0'].T;oldgap=old[np.arange(len(q)),truth]-np.stack([np.delete(old[i],truth[i]).max() for i in range(len(q))]);oldok=oldgap>1e-6
   for arm,p in templates.items():
    score=z[q]@p.T;gap=score[np.arange(len(q)),truth]-np.stack([np.delete(score[i],truth[i]).max() for i in range(len(q))]);correct=gap>1e-6
    for uid in range(1,11):
     m=u[q]==uid;sorting.append(dict(fold=fold,task=task,user=uid,arm=arm,windows=int(m.sum()),mean_genuine_hardest_impostor_gap=float(gap[m].mean()),original_errors=int((m&~oldok).sum()),original_correct=int((m&oldok).sum()),rescued=int((m&~oldok&correct).sum()),damaged=int((m&oldok&~correct).sum())))
 assert normviolations==0
 summary=[]
 for arm in ['R0','R1','R2','R3','R4','R5']:
  rr=[r for r in rows if r['arm']==arm];summary.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in rr])) for k in ['template_error','error_reduction','offset_alignment','offset_norm','error_reduced']}))
 look={r['arm']:r for r in summary};checks=[]
 for control in ['R0','R1','R3','R5']:
  improvement=1-look['R2']['template_error']/look[control]['template_error'];checks.append(dict(control=control,relative_error_reduction=improvement,passed=improvement>=.05))
 winners=sum(np.mean([r['template_error'] for r in rows if r['arm']=='R2' and r['user']==uid])<np.mean([r['template_error'] for r in rows if r['arm']=='R1' and r['user']==uid]) for uid in range(1,11));checks.append(dict(metric='users_improved_over_R1',value=int(winners),passed=bool(winners>=6)));passed=all(c['passed'] for c in checks)
 result=dict(status='COMPLETE_MECHANISM',seed=42,word_folds=3,target_user_spaces=30,models=150,summary=summary,per_task_user=rows,sorting_diagnostics=sorting,comparisons=paired(rows,'arm','R2',['R0','R1','R3','R4','R5'],['template_error','error_reduction']),Audio_read_audit=read_audit,original_development_or913_query_Audio_reads=0,formal_query_scores_read=0,no_authentication_thresholds_or_EER_computed=True,offset_norm_violations=0)
 (OUT/'mechanism_results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8');(OUT/'mechanism_gate_public.json').write_text(json.dumps(dict(passed=passed,checks=checks,development_allowed=passed,formal_allowed=False),indent=2),encoding='utf-8');print('MECHANISM_SUMMARY',json.dumps(summary),flush=True);print('MECHANISM_GATE',passed,flush=True)
if __name__=='__main__':
 torch.set_num_threads(2)
 with threadpool_limits(limits=2):run()
