"""Independent held-user/word role checks and template correction replay."""
import itertools,json,hashlib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from prepare import SOURCE,CACHE,PRIVATE,OUT,OPT,FOLDS,sha
from context import tensor_hash,IdentityEncoder
from correction import Corrector
from train_correction import read_audio

def norm(z):return z/np.maximum(np.sqrt(np.sum(z*z,axis=-1,keepdims=True)),1e-12)
def run():
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings'];r5=np.load(PRIVATE/'ACC_statistics_private.npz');x5=r5['features'];v5=r5['valid'];result=json.loads((OUT/'mechanism_results_public.json').read_text());maximum=0.;checked=0;normmax=0.;publics=[]
 reference_replay_error=0.
 for fold,held in enumerate(FOLDS):
  archive=np.load(CACHE/'reference_embeddings_private.npz');assert np.array_equal(archive['indices'],fit)
  state=torch.load(CACHE/f'reference_fold{fold}_private.pt',weights_only=True);normal=np.load(CACHE/f'normalization_fold{fold}_private.npz');training=np.isin(w,[v for v in OPT if v not in held]);assert state['heldout_words']==held and state['fit_words']==[v for v in OPT if v not in held] and state['seed']==42 and state['steps']==1000 and np.array_equal(normal['fit_indices'],fit[training])
  # Load the compressed frontend once, then reuse it for all reference spaces.
  if fold==0:acc=d['acc'][fit];frontend_valid=d['valid'][fit]
  xx=torch.tensor((acc-normal['mean'][None,:,None])/normal['std'][None,:,None]);vm=torch.tensor(frontend_valid);encoder=IdentityEncoder(8);encoder.load_state_dict(state['model']);encoder.eval()
  with torch.inference_mode():replayed=np.concatenate([encoder(xx[jj],vm[jj]).numpy() for jj in np.array_split(np.arange(len(fit)),16)])
  reference_replay_error=max(reference_replay_error,float(abs(replayed-ref[fold]).max()));assert reference_replay_error<1e-7
  z=ref[fold];models={};scales={}
  for uid in range(1,11):
   prefix=f'f{fold}_u{uid:02}';meta=json.loads((OUT/f'{prefix}_training_public.json').read_text())
   with np.load(PRIVATE/f'{prefix}_episodes_private.npz') as cache:c={k:cache[k] for k in ['S','T','training_pool','Audio_mean','Audio_std','ACC_mean','ACC_std','donor']}
   scales[uid]=c;pool=c['training_pool'];assert np.all(u[pool]!=uid) and not np.isin(w[pool],held).any()
   assert len(c['S'])==2000 and len(c['T'])==2000;initial=[]
   for task,S in enumerate(c['S']):
    us=u[S];words=np.unique(w[S]);assert len(set(us))==1 and us[0]!=uid and len(words)==2 and len(np.unique(S))==4 and not np.isin(w[S],held).any();remaining=[a for a in OPT if a not in held and a not in words]
    T=norm(np.stack([z[(u==us[0])&(w==word)].mean(0) for word in remaining]).mean(0)[None,:])[0];maximum=max(maximum,float(abs(T-c['T'][task]).max()));checked+=192
   for arm in ['R1','R2','R3','R4','R5']:
    path=PRIVATE/f'{prefix}_{arm}_private.pt';s=torch.load(path,weights_only=True);info=next(m for m in meta['models'] if m['arm']==arm);assert sha(path)==info['checkpoint_sha256'];assert s['target_user']==uid and s['fold']==fold and s['steps']==500
    torch.manual_seed(42);model=Corrector();assert tensor_hash(model.state_dict())==s['initial_sha256'];initial.append(s['initial_sha256']);model.load_state_dict(s['model']);model.eval();models[uid,arm]=model
   assert len(set(initial))==1;publics.append(dict(fold=fold,target_user=uid,models=5,training_rows=len(pool),registration_episodes=2000,actual_episode_uses=16000,each_episode_repeats=8,held_user_excluded=True,held_words_excluded=True))
  z=ref[fold].astype('float64')
  for task,sw in enumerate(itertools.combinations(held,2)):
   e=np.load(PRIVATE/f'evaluation_f{fold}_task{task}_private.npz');S=e['S'];T=e['T'];perm=e['Audio_identity_permutation'];mask=e['Audio_common_mask'];assert S.shape==(10,4) and np.all(w[S[:,:2]]==sw[0]) and np.all(w[S[:,2:]]==sw[1]) and np.all(u[S]==np.arange(1,11)[:,None]);assert np.array_equal(np.sort(perm),np.arange(10)) and np.all(perm!=np.arange(10))
   ar,av=read_audio(S.ravel());ar=ar.reshape(10,4,39);av=av.reshape(10,4);mm=av&av[perm]
   for j in [0,2]:mm[:,j:j+2]&=av[:,j:j+2].all(1)[:,None]
   assert np.array_equal(mask,mm);base=norm(z[S].mean(1));maximum=max(maximum,float(abs(base-e['R0_template']).max()))
   tw=[word for word in held if word not in sw];expectedT=np.stack([norm(np.stack([z[(u==uid)&(w==word)].mean(0) for word in tw]).mean(0)[None,:])[0] for uid in range(1,11)]);maximum=max(maximum,float(abs(T-expectedT).max()))
   for arm in ['R0','R1','R2','R3','R4','R5']:
    for uid in range(1,11):
     idx=uid-1;c=scales[uid]
     if arm=='R0':p=base[idx];delta=np.zeros(192)
     else:
      if arm=='R1':a=np.zeros((4,39));vm=np.zeros(4)
      elif arm=='R5':vm=v5[S[idx]];a=np.where(vm[:,None],(x5[S[idx]]-c['ACC_mean'])/c['ACC_std'],0)
      else:
       raw=ar[idx] if arm=='R2' else (ar[perm[idx]] if arm=='R3' else ar[idx,[1,0,3,2]]);vm=mask[idx];a=np.where(vm[:,None],(raw-c['Audio_mean'])/c['Audio_std'],0)
      with torch.inference_mode():p,delta,_=models[uid,arm](torch.tensor(z[S[idx]][None],dtype=torch.float32),torch.tensor(a[None],dtype=torch.float32),torch.tensor(vm[None],dtype=torch.float32))
      p=p.numpy()[0].astype('float64');delta=delta.numpy()[0].astype('float64')
     normmax=max(normmax,float(np.linalg.norm(delta)));maximum=max(maximum,float(abs(p-e[arm+'_template'][idx]).max()));error=float(1-p@T[idx]);row=next(r for r in result['per_task_user'] if (r['fold'],r['task'],r['user'],r['arm'])==(fold,task,uid,arm));maximum=max(maximum,abs(error-row['template_error']));checked+=193
 assert maximum<1e-7 and normmax<=.250001
 for r in result['summary']:
  rr=[a for a in result['per_task_user'] if a['arm']==r['arm']];assert abs(r['template_error']-np.mean([a['template_error'] for a in rr]))<1e-12
 gate=json.loads((OUT/'mechanism_gate_public.json').read_text());look={r['arm']:r for r in result['summary']};wins=sum(np.mean([r['template_error'] for r in result['per_task_user'] if r['arm']=='R2' and r['user']==uid])<np.mean([r['template_error'] for r in result['per_task_user'] if r['arm']=='R1' and r['user']==uid]) for uid in range(1,11));expected=all(look['R2']['template_error']<=.95*look[a]['template_error'] for a in ['R0','R1','R3','R5']) and wins>=6;assert expected==gate['passed']
 output=dict(status='PASS',models=150,corrector_spaces=30,independent_scalar_checks=checked,maximum_replay_error=maximum,reference_embedding_max_error=reference_replay_error,maximum_offset_norm=normmax,matched_initialization_verified=True,held_target_identity_and_words_excluded=True,registration_only_Audio_eval_reads=720,source_roles_checked=publics,gate_independently_recomputed=True,authentication_EER_HTER_not_computed=True,formal_query_scores_read=0)
 (OUT/'verification_public.json').write_text(json.dumps(output,indent=2),encoding='utf-8');print('INDEPENDENT_VERIFY_PASS',maximum,flush=True)
if __name__=='__main__':
 # Reference cache was extracted with four CPU threads; reproduce its numerical backend.
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
