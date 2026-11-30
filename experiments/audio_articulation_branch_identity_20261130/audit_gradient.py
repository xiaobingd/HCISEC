"""Diagnose strong-base shortcut on fit words only, without opening any query scores."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_articulation_cross_content_20261128'))
from formal_train import SOURCE,PRIVATE,SEEDS,FIT,OUT as OLDOUT,Student,Complement,batch_indices,GROUPS
from common import crossword_supcon
OUT=ROOT/'outputs/vr261130_audio_articulation_branch_identity'

def objective(z,labels,words):
 chunk=z.reshape(10,4,2,-1);proto=F.normalize(chunk[:,:2].reshape(10,4,-1).mean(1),dim=1)
 score=chunk[:,2:].reshape(40,-1)@proto.T;y=torch.arange(10).repeat_interleave(4)
 margin=score[torch.arange(40),y]-score.masked_fill(F.one_hot(y,10).bool(),-1e4).max(1).values
 loss=F.relu(.2-margin).mean()+.1*crossword_supcon(z,labels,words)
 return loss,margin

def run():
 torch.set_num_threads(4);data=np.load(SOURCE/'acc_private.npz');norm=np.load(SOURCE/'normalization_final_private.npz')
 fit=np.flatnonzero(np.isin(data['word'],FIT));assert np.array_equal(fit,norm['fit_indices'])
 # Only training features/labels enter this diagnostic.
 x=torch.tensor((data['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(data['valid'][fit])
 u,w=data['user'],data['word'];inverse=np.full(len(u),-1,dtype=int);inverse[fit]=np.arange(len(fit))
 cache=np.load(SOURCE/'teacher_private.npz');assert np.array_equal(cache['indices'],fit)
 vocab=json.loads((ROOT/'.runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json').read_text(encoding='utf-8'));M=np.zeros((392,5),dtype='float32')
 for c,tokens in enumerate(GROUPS):
  for t in tokens:
   if t in vocab:M[vocab[t],c]=1
 p=cache['posterior'];mass=p[...,1:].sum(-1);q=np.divide(p,mass[...,None],out=np.zeros_like(p),where=mass[...,None]>0);q[...,0]=0
 a=q@M;b=a.sum(-1);r=np.divide(a,b[...,None],out=np.zeros_like(a),where=b[...,None]>0)
 weight=mass*q[...,1:].max(-1)*b*cache['valid']*(mass>=.001);freq=(r*weight[...,None]).sum((0,1))/weight.sum()
 alpha=np.maximum(freq,.01)**-.5;alpha=np.minimum(alpha,alpha.min()*5);alpha/=alpha.mean();target=torch.tensor(r*alpha);weight=torch.tensor(weight)
 rows=[]
 for seed in SEEDS:
  batches=inverse[batch_indices(u,w,FIT,seed+3000,8)]
  for arm in ['A1','A3','A4']:
   model=Complement(Student(392,16));saved=torch.load(PRIVATE/f'final_{seed}_{arm}_private.pt',weights_only=True);model.load_state_dict(saved['model']);model.eval()
   params=list(model.encoder.parameters())+list(model.router.parameters())+list(model.shared.parameters());records=[]
   def gradient(loss):
    gg=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for p,g in zip(params,gg)])
   for ii in batches:
    labels=torch.tensor(u[fit[ii]]-1,dtype=torch.long);words=torch.tensor(w[fit[ii]],dtype=torch.long)
    z,logits,h,route,base,art=model(x[ii],valid[ii],.5)
    fused,fm=objective(z,labels,words);standalone,sm=objective(art,labels,words)
    artloss=-(target[ii]*logits.log_softmax(-1)).sum(-1).mul(weight[ii]).sum()/(target[ii].sum(-1)*weight[ii]).sum().clamp_min(1e-12)
    gf=gradient(fused);gs=gradient(standalone);ga=gradient(.1*artloss)
    records.append(dict(fused_identity_loss=float(fused.detach()),standalone_identity_loss=float(standalone.detach()),
     fused_hinge_violation_fraction=float((fm<.2).float().mean()),standalone_hinge_violation_fraction=float((sm<.2).float().mean()),
     fused_identity_gradient=float(gf.norm()),standalone_identity_gradient=float(gs.norm()),weighted_Audio_gradient=float(ga.norm()),
     weighted_Audio_to_fused_identity_gradient_ratio=float(ga.norm()/gf.norm().clamp_min(1e-12)),
     fused_Audio_gradient_cosine=float(F.cosine_similarity(gf[None],ga[None])),
     standalone_Audio_gradient_cosine=float(F.cosine_similarity(gs[None],ga[None]))))
   rows.append(dict(seed=seed,arm=arm,training_batches=8,mean={k:float(np.mean([v[k] for v in records])) for k in records[0]}))
   print('AUDIT_DONE',seed,arm,flush=True)
 result=dict(status='COMPLETE',scope='fit818 windows only;no registration/calibration/query scores or Audio read',rows=rows,
  warning='post-training diagnostic,not a causal proof;Audio gradient forA4 also evaluated against correct targets for comparability')
 (OUT/'training_gradient_audit_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':
 with threadpool_limits(limits=4):run()
