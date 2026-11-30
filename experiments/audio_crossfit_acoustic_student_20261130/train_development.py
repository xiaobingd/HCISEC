"""Fresh B0 first; fixed cached sharedTop16/Top8 auxiliary models only after candidate gate."""
import argparse,json,time,hashlib
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from context import SOURCE,PRIVATE,OUT,OPT,ARMS,IdentityEncoder,lock,digest,sha,tensor_hash,crossword_supcon
from objective import triplet

def train(seed,arms):
 spec=lock();audit=json.loads((OUT/'teacher_audit_public.json').read_text(encoding='utf-8'));assert audit['status']=='PASS' and audit['protocol_sha256']==digest(spec)
 d=np.load(SOURCE/'acc_private.npz');u,w=d['user'],d['word'];fit=np.flatnonzero(np.isin(w,OPT));norm=np.load(SOURCE/'normalization_development_private.npz');assert np.array_equal(norm['fit_indices'],fit)
 x=torch.tensor((d['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(d['valid'][fit]);labels=torch.tensor(u[fit]-1,dtype=torch.long);words=torch.tensor(w[fit],dtype=torch.long)
 cache=np.load(PRIVATE/f'sampling_development_{seed}_private.npz');global_batches=cache['batches'];positive=cache['positive'];tie=cache['tie_order']
 inv=np.full(len(u),-1,dtype=int);inv[fit]=np.arange(len(fit));batches=inv[global_batches];assert batches.min()>=0
 bh=hashlib.sha256(batches.tobytes()).hexdigest();ph=hashlib.sha256(positive.tobytes()).hexdigest();th=hashlib.sha256(tie.tobytes()).hexdigest()
 initial=None
 for arm in arms:
  path=PRIVATE/f'development_{seed}_{arm}_private.pt'
  if path.exists():
   s=torch.load(path,weights_only=True);assert s['protocol_sha256']==digest(spec) and s['steps']==1000;print('V2_REUSED',seed,arm,flush=True);continue
  selections=None;cg=None
  if arm!='B0':
   cg=json.loads((OUT/f'candidate_gate_seed{seed}_public.json').read_text(encoding='utf-8'));assert cg['passed']
   with np.load(PRIVATE/f'selections_development_{seed}_private.npz') as archive:selections={k:archive[k] for k in archive.files}
   assert sha(PRIVATE/f'selections_development_{seed}_private.npz')==cg['private_selection_cache_sha256']
  torch.manual_seed(seed);model=IdentityEncoder(12);model.train();ih=tensor_hash(model.state_dict())
  if initial is None:initial=ih
  assert initial==ih
  if arm!='B0':
   baseline=torch.load(PRIVATE/f'development_{seed}_B0_private.pt',weights_only=True);assert baseline['initial_sha256']==ih and baseline['batch_sha256']==bh and baseline['positive_sha256']==ph and baseline['tie_sha256']==th
  optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);params=list(model.backbone.parameters())+list(model.attention.parameters())+list(model.identity.parameters())
  trace=[];gradients=[];nu=np.zeros(10,dtype=int);nw=np.zeros(40,dtype=int);same=0;selected=0;usable=0;began=time.perf_counter();print('V2_STARTED',seed,arm,flush=True)
  for step,ii in enumerate(batches):
   optimizer.zero_grad();z=model(x[ii],valid[ii]);ce=F.cross_entropy(16*z@F.normalize(model.classifier.weight,dim=1).T,labels[ii]);sup=crossword_supcon(z,labels[ii],words[ii]);lp=z.sum()*0
   diag=dict(valid_anchors=0,active_fraction=0.,genuine_mean=0.,impostor_mean=0.)
   if arm!='B0':
    negative=torch.tensor(selections[arm+'_negative'][step].astype('int64'));keep=torch.tensor(selections[arm+'_keep'][step]);lp,diag=triplet(z,torch.tensor(positive[step].astype('int64')),negative,keep)
    chosen=negative[keep];nu+=np.bincount(labels[ii][chosen].numpy(),minlength=10);nw+=np.bincount(words[ii][chosen].numpy(),minlength=40)
    same+=int(((words[ii][negative]==words[ii,None])&keep).sum());selected+=int(keep.sum());usable+=diag['valid_anchors']
   loss=ce+.1*sup+.1*lp;assert torch.isfinite(loss)
   if step in [0,99,499,999]:
    def grad(l):
     gg=torch.autograd.grad(l,params,retain_graph=True,allow_unused=True);return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for p,g in zip(params,gg)])
    gc,gs,gt=grad(ce),grad(.1*sup),grad(.1*lp);gi=gc+gs
    gradients.append(dict(step=step+1,CE=float(gc.norm()),weighted_SupCon=float(gs.norm()),weighted_Triplet=float(gt.norm()),identity_Triplet_cosine=float(F.cosine_similarity(gi[None],gt[None]))))
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
   if (step+1)%100==0:
    row=dict(step=step+1,CE=float(ce.detach()),SupCon=float(sup.detach()),Triplet=float(lp.detach()),**diag,elapsed_s=time.perf_counter()-began);trace.append(row);print('V2_TRAIN',seed,arm,step+1,round(row['elapsed_s'],1),flush=True)
  payload=dict(model=model.state_dict(),seed=seed,arm=arm,stage='development',steps=1000,fit_words=OPT,protocol_sha256=digest(spec),initial_sha256=ih,batch_sha256=bh,positive_sha256=ph,tie_sha256=th)
  torch.save(payload,path)
  public=dict(seed=seed,arm=arm,steps=1000,fit_words=OPT,initial_sha256=ih,batch_sha256=bh,positive_sha256=ph,tie_sha256=th,
   checkpoint_sha256=sha(path),normalization_sha256=sha(SOURCE/'normalization_development_private.npz'),trace=trace,gradient=gradients,
   selected_negative_total=selected,sameword_negative_fraction=same/selected if selected else None,valid_anchor_fraction=usable/80000 if arm!='B0' else None,
   negative_user_counts=nu.tolist(),negative_word_counts={str(word):int(nw[word]) for word in OPT},
   shared_hard16_sha256=cg['shared_hard16_sha256'] if cg else None,reference_checkpoint_sha256=cg['reference_checkpoint_sha256'] if cg else None,
   reference_training_cost_reported_separately=True,query_Audio_reads=0,formal_query_scores_read=0)
  (OUT/f'development_{seed}_{arm}_training_public.json').write_text(json.dumps(public,indent=2),encoding='utf-8');print('V2_MODEL_COMPLETE',seed,arm,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--arms',nargs='+',choices=ARMS,default=['B0']);a=p.parse_args();torch.set_num_threads(4)
 if a.seed!=42:assert a.seed in json.loads((OUT/'confirmation_protocol_public.json').read_text(encoding='utf-8'))['seeds']
 with threadpool_limits(limits=4):train(a.seed,a.arms)
