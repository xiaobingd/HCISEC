"""Three independent8-word references; each heldout4 never affects fit or normalization."""
import json,time
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from study import SOURCE,PRIVATE,OUT,OPT,FOLDS,IdentityEncoder,lock,digest,sha,tensor_hash,batch_indices
from common import crossword_supcon

def run():
 s=lock();d=np.load(SOURCE/'acc_private.npz');u,w=d['user'],d['word']
 for fold,held in enumerate(FOLDS):
  words=[word for word in OPT if word not in held];fit=np.flatnonzero(np.isin(w,words));test=np.flatnonzero(np.isin(w,held));assert not np.isin(fit,test).any()
  path=PRIVATE/f'reference_fold{fold}_private.pt'
  if path.exists():
   old=torch.load(path,weights_only=True);assert old['protocol_sha256']==digest(s) and old['steps']==1000;continue
  values=d['acc'][fit].transpose(0,2,1)[d['valid'][fit]];mean=values.mean(0);std=np.maximum(values.std(0),1e-6)
  np.savez_compressed(PRIVATE/f'normalization_fold{fold}_private.npz',mean=mean,std=std,fit_indices=fit,heldout_indices=test)
  x=torch.tensor((d['acc'][fit]-mean[None,:,None])/std[None,:,None]);valid=torch.tensor(d['valid'][fit]);labels=torch.tensor(u[fit]-1,dtype=torch.long);wc=torch.tensor(w[fit],dtype=torch.long)
  inverse=np.full(len(u),-1,dtype=int);inverse[fit]=np.arange(len(fit));batches=inverse[batch_indices(u,w,words,42+fold,1000)];assert batches.min()>=0
  torch.manual_seed(42);model=IdentityEncoder(8);initial=tensor_hash(model.state_dict());optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);trace=[];began=time.perf_counter()
  for step,ii in enumerate(batches):
   optimizer.zero_grad();z=model(x[ii],valid[ii]);ce=F.cross_entropy(16*z@F.normalize(model.classifier.weight,dim=1).T,labels[ii]);sup=crossword_supcon(z,labels[ii],wc[ii]);loss=ce+.1*sup
   assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
   if (step+1)%100==0:
    trace.append(dict(step=step+1,CE=float(ce.detach()),SupCon=float(sup.detach()),elapsed_s=time.perf_counter()-began));print('CROSSFIT_REFERENCE',fold,step+1,flush=True)
  torch.save(dict(model=model.state_dict(),steps=1000,seed=42,fold=fold,fit_words=words,heldout_words=held,protocol_sha256=digest(s),initial_sha256=initial),path)
  (OUT/f'reference_fold{fold}_training_public.json').write_text(json.dumps(dict(fold=fold,seed=42,initialization_seed=42,batch_sampling_seed=42+fold,steps=1000,fit_words=words,heldout_words=held,fit_windows=len(fit),heldout_windows=len(test),
   normalization_fit_words=words,reference_checkpoint_sha256=sha(path),initial_sha256=initial,trace=trace,heldout_used_for_training=False),indent=2),encoding='utf-8')
 print('ALL_CROSSFIT_REFERENCES_COMPLETE',flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
