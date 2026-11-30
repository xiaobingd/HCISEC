import argparse,json,time,hashlib
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from context import SOURCE,PRIVATE,OUT,OPT,ARMS,IdentityEncoder,lock,digest,sha,tensor_hash,crossword_supcon
from objective import prototype_hinge

def train(seed):
 spec=lock();audit=json.loads((OUT/f'candidate_audit_seed{seed}_public.json').read_text());assert audit['status']=='PASS'
 if seed!=42:assert json.loads((OUT/'development_gate_seed42_public.json').read_text())['passed']
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));norm=np.load(SOURCE/'normalization_development_private.npz');assert np.array_equal(norm['fit_indices'],fit)
 x=torch.tensor((d['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(d['valid'][fit]);labels=torch.tensor(d['user'][fit]-1,dtype=torch.long);words=torch.tensor(d['word'][fit],dtype=torch.long)
 path=PRIVATE/f'episodes_{seed}_private.npz';assert sha(path)==audit['episodes_sha256']
 with np.load(path) as f:cache={k:f[k] for k in f.files}
 reverse=np.full(len(d['user']),-1,dtype='int64');reverse[fit]=np.arange(len(fit));batches=reverse[cache['batches']];assert batches.min()>=0
 bh=hashlib.sha256(batches.tobytes()).hexdigest();th=hashlib.sha256(cache['tie'].tobytes()).hexdigest()
 for arm in ARMS:
  target=PRIVATE/f'development_{seed}_{arm}_private.pt'
  if target.exists():
   saved=torch.load(target,weights_only=True);assert saved['protocol_sha256']==digest(spec) and saved['steps']==1000;continue
  torch.manual_seed(seed);model=IdentityEncoder(12);model.train();ih=tensor_hash(model.state_dict());optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
  params=list(model.backbone.parameters())+list(model.attention.parameters())+list(model.identity.parameters());trace=[];gradient=[];selected_counts=np.zeros(10,dtype=int);started=time.perf_counter()
  print('SELECTIVE_STARTED',seed,arm,flush=True)
  for step,ii in enumerate(batches):
   optimizer.zero_grad();z=model(x[ii],valid[ii]);ce=F.cross_entropy(16*z@F.normalize(model.classifier.weight,dim=1).T,labels[ii]);sup=crossword_supcon(z,labels[ii],words[ii]);hinge=z.sum()*0;diag=dict(active_fraction=0.,genuine_mean=0.,impostor_mean=0.)
   if arm!='C0':
    support=torch.tensor(cache['support'][step]);query=torch.tensor(cache['query'][step]);chosen=torch.tensor(cache[arm+'_selected'][step]);hinge,diag=prototype_hinge(z,support,query,labels[ii][query],chosen);selected_counts+=np.bincount(chosen.numpy().ravel(),minlength=10)
   if step in [0,99,199,499,999]:
    def grad(l):
     gg=torch.autograd.grad(l,params,retain_graph=True,allow_unused=True);return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(gg,params)])
    gc,gs,gh=grad(ce),grad(.1*sup),grad(.1*hinge);gi=gc+gs
    gradient.append(dict(step=step+1,CE=float(gc.norm()),weighted_SupCon=float(gs.norm()),weighted_hinge=float(gh.norm()),identity_hinge_cosine=float(F.cosine_similarity(gi[None],gh[None]))))
   loss=ce+.1*sup+.1*hinge;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
   if (step+1)%100==0:
    row=dict(step=step+1,CE=float(ce.detach()),SupCon=float(sup.detach()),hinge=float(hinge.detach()),**diag,elapsed_s=time.perf_counter()-started);trace.append(row);print('SELECTIVE_TRAIN',seed,arm,step+1,round(row['elapsed_s'],1),flush=True)
  payload=dict(model=model.state_dict(),seed=seed,arm=arm,steps=1000,stage='development',fit_words=OPT,protocol_sha256=digest(spec),initial_sha256=ih,batch_sha256=bh,tie_sha256=th,episodes_sha256=sha(path));torch.save(payload,target)
  public=dict(seed=seed,arm=arm,steps=1000,initial_sha256=ih,batch_sha256=bh,tie_sha256=th,episodes_sha256=sha(path),checkpoint_sha256=sha(target),normalization_sha256=sha(SOURCE/'normalization_development_private.npz'),trace=trace,gradient=gradient,selected_negative_identity_counts=selected_counts.tolist(),query_Audio_reads=0,formal_query_scores_read=0)
  (OUT/f'development_{seed}_{arm}_training_public.json').write_text(json.dumps(public,indent=2),encoding='utf-8');print('SELECTIVE_COMPLETE',seed,arm,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);a=p.parse_args();torch.set_num_threads(4)
 with threadpool_limits(limits=4):train(a.seed)
