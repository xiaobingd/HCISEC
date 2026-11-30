"""Thirty held-user/held-word spaces, matched five-arm enrollment-only correction."""
import json,time,itertools,hashlib
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from prepare import SOURCE,CACHE,PRIVATE,OUT,OPT,FOLDS,sha
from context import tensor_hash,base
selected_rows=base.selected_rows
from correction import Corrector,objective

def unit(z):return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
def read_audio(rows):
 rows=np.asarray(rows);unique,reverse=np.unique(rows,return_inverse=True)
 path=CACHE/'acoustic_features_private.npz'
 return selected_rows(path,'features',unique)[reverse],selected_rows(path,'valid',unique)[reverse]
def scale(raw,valid):
 mean=raw[valid].astype('float64').mean(0);std=np.maximum(raw[valid].astype('float64').std(0),1e-6);return np.where(valid[:,None],(raw-mean)/std,0),mean,std

def run(folds=range(3)):
 prep=json.loads((OUT/'input_audit_public.json').read_text());assert prep['status']=='PASS';d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];r5=np.load(PRIVATE/'ACC_statistics_private.npz');assert np.array_equal(r5['indices'],fit);ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings'];assert sha(PRIVATE/'ACC_statistics_private.npz')==prep['cache_sha256'];raw5=r5['features'];valid5=r5['valid'];whole_started=time.perf_counter()
 for fold in folds:
  held=FOLDS[fold]
  words=[v for v in OPT if v not in held];z=ref[fold];pairs=list(itertools.combinations(words,2))
  for target in range(1,11):
   prefix=f'f{fold}_u{target:02}';done=OUT/f'{prefix}_training_public.json'
   if done.exists():continue
   pool=np.flatnonzero((u!=target)&np.isin(w,words));assert len(pool)>0;raw,av=read_audio(pool);a,am,astd=scale(raw,av);b5,bm,bs=scale(raw5[pool],valid5[pool]);assert np.isfinite(a).all() and np.isfinite(b5).all()
   rng=np.random.default_rng(42000+fold*100+target);donor=np.arange(len(pool))
   for word in words:
    ii=np.flatnonzero((w[pool]==word)&av);allowed=u[pool[ii],None]!=u[pool[ii]][None,:];row,col=linear_sum_assignment(np.where(allowed,rng.random(allowed.shape),np.inf));donor[ii[row]]=ii[col]
   assert np.all(u[pool[donor[av]]]!=u[pool[av]]) and np.all(w[pool[donor]]==w[pool])
   users=[v for v in range(1,11) if v!=target];userseq=np.tile(rng.permutation(users),223)[:2000];pairseq=np.tile(rng.permutation(len(pairs)),72)[:2000];S=[];T=[];R2=[];R3=[];R4=[];M=[];V5=[];A5=[]
   for uid,pairindex in zip(userseq,pairseq):
    selected=pairs[pairindex];ss=np.array([j for word in selected for j in rng.choice(np.flatnonzero((u[pool]==uid)&(w[pool]==word)),2,replace=False)]);remain=[word for word in words if word not in selected];center=unit(np.stack([z[(u==uid)&(w==word)].mean(0) for word in remain]).mean(0)[None,:])[0]
    mask=av[ss].copy();other=donor[ss];mask&=av[other]
    for j in [0,2]:
     if not av[ss[j:j+2]].all():mask[j:j+2]=False
    swapped=ss[[1,0,3,2]];S.append(pool[ss]);T.append(center);R2.append(np.where(mask[:,None],a[ss],0));R3.append(np.where(mask[:,None],a[other],0));R4.append(np.where(mask[:,None],a[swapped],0));M.append(mask);A5.append(b5[ss]);V5.append(valid5[pool[ss]])
   S=np.stack(S);T=np.stack(T);M=np.stack(M);A={'R1':np.zeros((2000,4,39)),'R2':np.stack(R2),'R3':np.stack(R3),'R4':np.stack(R4),'R5':np.stack(A5)};masks={'R1':np.zeros((2000,4)),'R2':M,'R3':M,'R4':M,'R5':np.stack(V5)}
   np.savez_compressed(PRIVATE/f'{prefix}_episodes_private.npz',S=S,T=T,training_pool=pool,Audio_mean=am,Audio_std=astd,ACC_mean=bm,ACC_std=bs,donor=donor,**{k+'_a':v for k,v in A.items()},**{k+'_mask':v for k,v in masks.items()})
   x=torch.tensor(z[S],dtype=torch.float32);truth=torch.tensor(T,dtype=torch.float32);public=[];batchhash=hashlib.sha256(S.tobytes()+T.tobytes()).hexdigest()
   for arm in ['R1','R2','R3','R4','R5']:
    torch.manual_seed(42);model=Corrector();ih=tensor_hash(model.state_dict());optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);aa=torch.tensor(A[arm],dtype=torch.float32);mm=torch.tensor(masks[arm],dtype=torch.float32);trace=[];began=time.perf_counter()
    for step in range(500):
     ii=(np.arange(32)+step*32)%2000;optimizer.zero_grad();p,delta,_=model(x[ii],aa[ii],mm[ii]);loss=objective(p,delta,truth[ii]);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
     if (step+1)%100==0:trace.append(dict(step=step+1,loss=float(loss.detach()),delta_norm=float(delta.detach().norm(dim=1).mean())))
    path=PRIVATE/f'{prefix}_{arm}_private.pt';torch.save(dict(model=model.state_dict(),initial_sha256=ih,episode_sha256=batchhash,steps=500,fold=fold,target_user=target,arm=arm),path);public.append(dict(arm=arm,steps=500,initial_sha256=ih,episode_sha256=batchhash,checkpoint_sha256=sha(path),trace=trace,elapsed_s=time.perf_counter()-began))
   assert len({v['initial_sha256'] for v in public})==1
   done.write_text(json.dumps(dict(status='COMPLETE',fold=fold,target_user=target,seed=42,episodes=2000,steps=500,batch=32,training_user_excludes_target=True,training_words=words,held_words=held,Audio_train_rows_read=len(pool),source_Audio_pool_sha256=hashlib.sha256(pool.tobytes()).hexdigest(),models=public,elapsed_total_s=time.perf_counter()-whole_started),indent=2),encoding='utf-8');print('CORRECTION_SPACE_COMPLETE',fold,target,round(time.perf_counter()-whole_started,1),flush=True)
 print('CORRECTOR_FOLDS_COMPLETE',list(folds),flush=True)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--fold',type=int,choices=[0,1,2]);args=parser.parse_args();torch.set_num_threads(2)
 with threadpool_limits(limits=2):run(range(3) if args.fold is None else [args.fold])
