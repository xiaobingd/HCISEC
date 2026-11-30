"""Strong OPT-only baseline and matched fused-versus-standalone objective ablations."""
import argparse,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from study import ROOT,SOURCE,OUT,PRIVATE,OPT,DEV,ARMS,Student,Complement,batch_indices,GROUPS,sha,digest,lock
from common import crossword_supcon,shifted_posteriors
from train_development import tensor_hash
from audit_gradient import objective

def inputs():
 data=np.load(SOURCE/'acc_private.npz');u,w=data['user'],data['word'];allowed=np.flatnonzero(np.isin(w,OPT+DEV));fit=np.isin(w[allowed],OPT)
 norm=np.load(SOURCE/'normalization_development_private.npz');assert np.array_equal(norm['fit_indices'],allowed[fit])
 x=torch.tensor((data['acc'][allowed]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(data['valid'][allowed])
 np.savez_compressed(PRIVATE/'normalization_private.npz',mean=norm['mean'],std=norm['std'],fit_indices=allowed[fit])
 return data,allowed,fit,x,valid

def targets(data,allowed,fit,seed):
 cache=np.load(SOURCE/'teacher_private.npz');assert np.array_equal(cache['indices'],allowed)
 p=cache['posterior'][fit];vm=cache['valid'][fit];wrong,_,_=shifted_posteriors(p,vm,seed)
 vocab=json.loads((ROOT/'.runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json').read_text(encoding='utf-8'));M=np.zeros((392,5),dtype='float32')
 for c,tokens in enumerate(GROUPS):
  for token in tokens:
   if token in vocab:M[vocab[token],c]=1
 def coarse(p):
  mass=p[...,1:].sum(-1);q=np.divide(p,mass[...,None],out=np.zeros_like(p),where=mass[...,None]>0);q[...,0]=0
  a=q@M;b=a.sum(-1);r=np.divide(a,b[...,None],out=np.zeros_like(a),where=b[...,None]>0)
  weight=mass*q[...,1:].max(-1)*b*vm*(mass>=.001);freq=(r*weight[...,None]).sum((0,1))/weight.sum()
  alpha=np.maximum(freq,.01)**-.5;alpha=np.minimum(alpha,alpha.min()*5);alpha/=alpha.mean()
  return torch.tensor(r*alpha),torch.tensor(weight)
 correct=coarse(p);shuffled=coarse(wrong)
 assert torch.allclose((correct[0]*correct[1][...,None]).sum(1),(shuffled[0]*shuffled[1][...,None]).sum(1),atol=2e-4)
 return correct,shuffled

def run(seed,arms):
 spec=lock();data,allowed,fit,xall,vall=inputs();x=xall[fit];valid=vall[fit];u=data['user'];w=data['word']
 labels=torch.tensor(u[allowed][fit]-1,dtype=torch.long);words=torch.tensor(w[allowed][fit],dtype=torch.long)
 inverse=np.full(len(u),-1,dtype=int);inverse[allowed[fit]]=np.arange(int(fit.sum()))
 batches=inverse[batch_indices(u,w,OPT,seed,1500)];assert (batches>=0).all()
 basepath=PRIVATE/f'base_{seed}_private.pt'
 if basepath.exists():
  bsave=torch.load(basepath,weights_only=True);assert bsave['protocol_sha256']==digest(spec)
 else:
  torch.manual_seed(seed);base=Student(392,12);base.train();optimizer=torch.optim.AdamW(base.parameters(),lr=.0003,weight_decay=.01);trace=[];began=time.perf_counter()
  for step,ii in enumerate(batches[:1000]):
   optimizer.zero_grad();z,*_=base(x[ii],valid[ii]);loss=F.cross_entropy(16*z@F.normalize(base.classifier.weight,dim=1).T,labels[ii])+.1*crossword_supcon(z,labels[ii],words[ii])
   assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(base.parameters(),1);optimizer.step()
   if (step+1)%100==0:trace.append(dict(step=step+1,loss=float(loss.detach()),elapsed_s=time.perf_counter()-began));print('BASE',seed,step+1,flush=True)
  bsave=dict(model=base.state_dict(),steps=1000,seed=seed,protocol_sha256=digest(spec));torch.save(bsave,basepath)
  (OUT/f'base_{seed}_training_public.json').write_text(json.dumps(dict(seed=seed,steps=1000,fit_windows=int(fit.sum()),fit_words=OPT,trace=trace,checkpoint_sha256=sha(basepath)),indent=2),encoding='utf-8')
 correct,wrong=targets(data,allowed,fit,seed);firstinit=None
 for arm in arms:
  path=PRIVATE/f'{seed}_{arm}_private.pt'
  if path.exists():
   saved=torch.load(path,weights_only=True);assert saved['protocol_sha256']==digest(spec) and saved['steps']==1500;print('REUSED',seed,arm,flush=True);continue
  torch.manual_seed(seed);base=Student(392,12);base.load_state_dict(bsave['model']);model=Complement(base);art_classifier=nn.Linear(64,10,bias=False)
  initial=tensor_hash(model.state_dict())+tensor_hash(art_classifier.state_dict())
  if firstinit is None:firstinit=initial
  assert initial==firstinit
  frozen=tensor_hash(model.base.state_dict());optimizer=torch.optim.AdamW([p for p in list(model.parameters())+list(art_classifier.parameters()) if p.requires_grad],lr=.0003,weight_decay=.01)
  trace=[];began=time.perf_counter();print('CANDIDATE_STARTED',seed,arm,flush=True)
  for step,ii in enumerate(batches):
   model.train();optimizer.zero_grad();z,logits,h,r,base,art=model(x[ii],valid[ii],.5)
   identity_z=art if arm.startswith('S') else z;head=art_classifier if arm.startswith('S') else model.classifier
   if step<500:identity=F.cross_entropy(16*identity_z@F.normalize(head.weight,dim=1).T,labels[ii])+.1*crossword_supcon(identity_z,labels[ii],words[ii])
   else:identity,_=objective(identity_z,labels[ii],words[ii])
   auxiliary=z.sum()*0
   if not arm.endswith('0'):
    target,weight=correct if arm.endswith('1') else wrong;weighted=target[ii]
    auxiliary=-(weighted*logits.log_softmax(-1)).sum(-1).mul(weight[ii]).sum()/(weighted.sum(-1)*weight[ii]).sum().clamp_min(1e-12)
   loss=identity+(1. if step<500 else .1)*auxiliary;assert torch.isfinite(loss);loss.backward()
   assert all(p.grad is None for p in model.base.parameters())
   routegrad=float(model.router.weight.grad.norm());torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(art_classifier.parameters()),1);optimizer.step();model.update_centers(h.detach(),r.detach(),labels[ii])
   if (step+1)%100==0:
    row=dict(step=step+1,identity=float(identity.detach()),auxiliary=float(auxiliary.detach()),route_gradient=routegrad,elapsed_s=time.perf_counter()-began);trace.append(row);print('CANDIDATE',seed,arm,step+1,round(row['elapsed_s'],1),flush=True)
  model.eval();num=torch.zeros(10,5,64);den=torch.zeros(10,5)
  with torch.inference_mode():
   for ii in np.array_split(np.arange(len(x)),20):
    _,_,h,r,_,_=model(x[ii],valid[ii])
    for uid in range(10):
     take=labels[ii]==uid
     if take.any():num[uid]+=torch.einsum('btc,btd->cd',r[take],h[take]);den[uid]+=r[take].sum((0,1))
   assert (den>0).all();model.centers.copy_((num/den[...,None]).mean(0));model.center_support.copy_(den.mean(0))
  assert tensor_hash(model.base.state_dict())==frozen
  batchhash=__import__('hashlib').sha256(batches.tobytes()).hexdigest()
  saved=dict(model=model.state_dict(),art_classifier=art_classifier.state_dict(),seed=seed,arm=arm,steps=1500,protocol_sha256=digest(spec),base_sha256=frozen,initial_sha256=initial,batch_sha256=batchhash)
  torch.save(saved,path)
  (OUT/f'{seed}_{arm}_training_public.json').write_text(json.dumps(dict(seed=seed,arm=arm,steps=1500,fit_words=OPT,fit_windows=len(x),base_frozen=True,
   base_sha256=frozen,initial_sha256=initial,batch_sha256=batchhash,checkpoint_sha256=sha(path),centers_sha256=__import__('hashlib').sha256(model.centers.numpy().tobytes()).hexdigest(),trace=trace),indent=2),encoding='utf-8')
  print('CANDIDATE_COMPLETE',seed,arm,flush=True)
 print('TRAINING_PHASE_COMPLETE',seed,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--arms',nargs='+',default=ARMS);a=p.parse_args();assert set(a.arms)<=set(ARMS)
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run(a.seed,a.arms)
