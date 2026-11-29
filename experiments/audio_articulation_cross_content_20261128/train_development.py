"""Full 500+1000-step development phase, with strictly12-word frozen baseline."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/audio_phonetic_cross_content_20261127'))
from common import Student,crossword_supcon,template,shifted_posteriors
from train import batch_indices
from prepare_acc import OPT,DEV
from model import Complement
from audit import GROUPS

SOURCE=ROOT/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic'
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/articulation'
OUT=ROOT/'outputs/vr261128_audio_articulation_cross_content'
def tensor_hash(state):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in state.values())).hexdigest()

def main():
 torch.set_num_threads(4);PRIVATE.mkdir(exist_ok=True);data=np.load(SOURCE/'acc_private.npz');u,w=data['user'],data['word'];valid=data['valid'];fit=np.flatnonzero(np.isin(w,OPT))
 acc=data['acc'];values=acc[fit].transpose(0,2,1)[valid[fit]];mean=values.mean(0);std=np.maximum(values.std(0),1e-6);x=torch.tensor((acc-mean[None,:,None])/std[None,:,None]);valid=torch.tensor(valid)
 np.savez_compressed(PRIVATE/'development_normalization_private.npz',mean=mean,std=std,fit_indices=fit)
 cache=np.load(SOURCE/'teacher_private.npz');q=cache['posterior'];mask=cache['valid'];inverse=np.full(len(u),-1,dtype=int);inverse[cache['indices']]=np.arange(len(q))
 vocab=json.loads((ROOT/'.runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json').read_text(encoding='utf-8'));M=np.zeros((392,5),dtype='float32')
 for c,phones in enumerate(GROUPS):
  for phone in phones:
   if phone in vocab:M[vocab[phone],c]=1
 lex=json.loads((ROOT/'outputs/vr261127_audio_phonetic_cross_content/lexicon_public.json').read_text())['lexicon']
 dictionary=np.zeros_like(q);dm=np.zeros_like(mask)
 for i,j in enumerate(cache['indices']):dictionary[i],dm[i]=template(lex[str(w[j])]['ids'],392)
 wrong,perm,_=shifted_posteriors(q,mask,42)
 def coarse(p,vm):
  mass=p[...,1:].sum(-1);conditional=np.divide(p,mass[...,None],out=np.zeros_like(p),where=mass[...,None]>0);conditional[...,0]=0
  a=conditional@M;b=a.sum(-1);r=np.divide(a,b[...,None],out=np.zeros_like(a),where=b[...,None]>0)
  weight=mass*conditional[...,1:].max(-1)*b*vm*(mass>=.001);sel=np.isin(w[cache['indices']],OPT)
  freq=(r[sel]*weight[sel,:,None]).sum((0,1))/weight[sel].sum();alpha=np.maximum(freq,.01)**-.5;alpha=np.minimum(alpha,alpha.min()*5);alpha/=alpha.mean()
  return r,weight,alpha
 targets={'A2':coarse(dictionary,dm),'A3':coarse(q,mask),'A4':coarse(wrong,mask)}
 saved=torch.load(SOURCE/'development_42_T0_private.pt',weights_only=True);assert saved['stage']=='development'
 batches=batch_indices(u,w,OPT,42,1500);np.savez_compressed(PRIVATE/'development_batches_private.npz',batches=batches)
 labels=torch.tensor(u-1,dtype=torch.long);words=torch.tensor(w,dtype=torch.long)
 for arm in ['A1','A2','A3','A4']:
  path=PRIVATE/f'development_42_{arm}_private.pt'
  if path.exists():print('DEVELOPMENT_REUSED',arm,flush=True);continue
  torch.manual_seed(42);base=Student(392,12);base.load_state_dict(saved['model']);model=Complement(base);model.train();frozen=tensor_hash(model.base.state_dict())
  optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003,weight_decay=.01);trace=[];began=time.perf_counter()
  for step,ii in enumerate(batches):
   optimizer.zero_grad();z,logits,h,route,zb,za=model(x[ii],valid[ii],.5);sup=crossword_supcon(z,labels[ii],words[ii])
   if step<500:identity=F.cross_entropy(16*z@F.normalize(model.classifier.weight,dim=1).T,labels[ii])+.1*sup
   else:
    chunks=z.reshape(10,4,2,256);prototype=F.normalize(chunks[:,:2].reshape(10,4,256).mean(1),dim=1);query=chunks[:,2:].reshape(40,256);score=query@prototype.T;y=torch.arange(10).repeat_interleave(4)
    genuine=score[torch.arange(40),y];hard=score.masked_fill(F.one_hot(y,10).bool(),-1e4).max(1).values;identity=F.relu(.2+hard-genuine).mean()+.1*sup
   art=z.sum()*0
   if arm!='A1':
    rr,ww,aa=targets[arm];jj=inverse[ii];r=torch.tensor(rr[jj]);weight=torch.tensor(ww[jj]);alpha=torch.tensor(aa);weighted=r*alpha
    art=-(weighted*logits.log_softmax(-1)).sum(-1).mul(weight).sum()/(weighted.sum(-1)*weight).sum().clamp_min(1e-12)
   loss=identity+(1. if step<500 else .1)*art;assert torch.isfinite(loss);loss.backward()
   assert all(p.grad is None for p in model.base.parameters());torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();model.update_centers(h.detach(),route.detach(),labels[ii])
   if (step+1)%100==0:
    row=dict(step=step+1,identity=float(identity.detach()),articulation=float(art.detach()),route_gradient=float(model.router.weight.grad.norm()),elapsed_s=time.perf_counter()-began);trace.append(row);print('ARTICULATION_DEV',arm,row,flush=True)
  assert tensor_hash(model.base.state_dict())==frozen
  # Re-estimate final centers using training identities equally, never enrollment/query.
  model.eval();numerator=torch.zeros(10,5,64);denominator=torch.zeros(10,5)
  with torch.inference_mode():
   for ii in np.array_split(fit,20):
    _,_,h,r,_,_=model(x[ii],valid[ii]);
    for uid in range(10):
     take=labels[ii]==uid
     if take.any():numerator[uid]+=torch.einsum('btc,btd->cd',r[take],h[take]);denominator[uid]+=r[take].sum((0,1))
   model.centers.copy_((numerator/denominator[...,None].clamp_min(1e-6)).mean(0));model.center_support.copy_(denominator.mean(0))
  torch.save(dict(model=model.state_dict(),steps=1500,fit_words=OPT,base_sha256=frozen,trace=trace,gamma=.5),path)
  (OUT/f'development_{arm}_public.json').write_text(json.dumps(dict(arm=arm,steps=1500,fit_words=OPT,base_frozen=True,base_sha256=frozen,trace=trace),indent=2))
 print('DEVELOPMENT_TRAINING_COMPLETE;FORMAL_TRAINING_NOT_STARTED',flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=4):main()
