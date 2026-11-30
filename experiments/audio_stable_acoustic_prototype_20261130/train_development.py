import json,time,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from audit_prototypes import SOURCE,CACHE,PRIVATE,OUT,OPT,ROOT,sha,digest,prototypes
from context import IdentityEncoder,tensor_hash
from common import crossword_supcon
from objective import Predictor,grouped_huber

def run():
 assert json.loads((OUT/'prototype_gate_public.json').read_text())['passed']
 d=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(d['word'],OPT));u,w=d['user'][fit],d['word'][fit];a=np.load(CACHE/'acoustic_features_private.npz');assert np.array_equal(a['indices'],fit);valid=a['valid'];raw=a['features'];mean=raw[valid].astype('float64').mean(0);std=np.maximum(raw[valid].astype('float64').std(0),1e-6);t=(np.where(np.isfinite(raw),raw,mean)-mean)/std;proto,means=prototypes(t,u,w,valid,OPT)
 rng=np.random.default_rng(42001);perm=rng.permutation(10)
 while np.any(perm==np.arange(10)):perm=rng.permutation(10)
 loo=(means.sum(1)[:,None,:]-means)/(len(OPT)-1);wp={v:i for i,v in enumerate(OPT)};targets={'E2':np.stack([loo[uid-1,wp[word]] for uid,word in zip(u,w)]),'E3':np.stack([loo[perm[uid-1],wp[word]] for uid,word in zip(u,w)])}
 code=rng.normal(size=(10,39));code-=code.mean(0)
 for sl in [slice(0,7),slice(7,None)]:code[:,sl]*=np.sqrt(np.mean(proto[:,sl]**2)/np.mean(code[:,sl]**2))
 targets['E4']=code[u-1];donor=np.arange(len(fit));mask=valid.copy()
 for uid in range(1,11):
  for word in OPT:
   ii=np.flatnonzero(valid&(u==uid)&(w==word))
   if len(ii)<2:mask[ii]=False;continue
   order=rng.permutation(ii);donor[order]=np.roll(order,1)
 targets['E5']=t[donor];targets['E6']=t
 br=np.random.default_rng(42424);batches=[]
 for step in range(1000):
  ww=br.choice(OPT,4,replace=False);batches.append(np.array([j for uid in range(1,11) for word in ww for j in br.choice(np.flatnonzero((u==uid)&(w==word)),2,replace=False)],dtype='int64'))
 batches=np.stack(batches);bh=hashlib.sha256(batches.tobytes()).hexdigest();np.savez_compressed(PRIVATE/'development_targets_private.npz',indices=fit,mean=mean,std=std,prototype=proto,leaveonewordout=loo,code=code,identity_permutation=perm,donor=donor,mask=mask,batches=batches,**targets)
 basepath=ROOT/'outputs/vr261119_10x40_raw_acc/phonetic_aware_contrastive_v2_20261130/development_42_B0_private.pt';s=torch.load(basepath,weights_only=True);assert s['steps']==1000 and s['fit_words']==OPT
 norm=np.load(SOURCE/'normalization_development_private.npz');assert np.array_equal(norm['fit_indices'],fit);x=torch.tensor((d['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vm=torch.tensor(d['valid'][fit]);base=IdentityEncoder(12);base.load_state_dict(s['model']);base.eval();before=tensor_hash(base.state_dict())
 for p in base.parameters():p.requires_grad_(False)
 with torch.inference_mode():basez=torch.tensor(np.concatenate([base(x[ii],vm[ii]).numpy() for ii in np.array_split(np.arange(len(fit)),16)]))
 labels=torch.tensor(u-1,dtype=torch.long);words=torch.tensor(w);mm=torch.tensor(mask);initial=[];summaries=[]
 for arm in ['E1','E2','E3','E4','E5','E6']:
  torch.manual_seed(42);branch=Predictor('P3');head=nn.Linear(231,10,bias=False);params=list(branch.parameters())+list(head.parameters());ih=tensor_hash(branch.state_dict())+tensor_hash(head.state_dict());initial.append(ih);optimizer=torch.optim.AdamW(params,lr=.0003,weight_decay=.01);trace=[];started=time.perf_counter();target=torch.tensor(targets.get(arm,t),dtype=torch.float32)
  print('PROTOTYPE_TRAIN_STARTED',arm,flush=True)
  for step,ii in enumerate(batches):
   optimizer.zero_grad();r=branch(x[ii],vm[ii]);z=F.normalize(torch.cat([basez[ii],.5*F.normalize(r,dim=1)],1),dim=1);ce=F.cross_entropy(16*z@F.normalize(head.weight,dim=1).T,labels[ii]);sup=crossword_supcon(z,labels[ii],words[ii]);identity=ce+.1*sup;aux=grouped_huber(r,target[ii],mm[ii]) if arm!='E1' else r.sum()*0
   gn=None;cos=None
   if (step+1)%100==0:
    bp=list(branch.parameters())
    def grad(loss):return torch.cat([g.flatten() for g in torch.autograd.grad(loss,bp,retain_graph=True)])
    gi,ga=grad(identity),grad(.1*aux);gn=float(ga.norm());cos=float(F.cosine_similarity(gi[None],ga[None]))
   loss=identity+.1*aux;loss.backward();torch.nn.utils.clip_grad_norm_(params,1);optimizer.step()
   if (step+1)%100==0:
    row=dict(step=step+1,CE=float(ce.detach()),SupCon=float(sup.detach()),Huber=float(aux.detach()),auxiliary_gradient_norm=gn,identity_auxiliary_gradient_cosine=cos,output_variance=float(r.detach().var(0).mean()),regression_MSE=float((r.detach()[mm[ii]]-target[ii][mm[ii]]).square().mean()),elapsed_s=time.perf_counter()-started);trace.append(row);print('PROTOTYPE_TRAIN',arm,step+1,round(row['elapsed_s'],1),flush=True)
  path=PRIVATE/f'development_42_{arm}_private.pt';torch.save(dict(branch=branch.state_dict(),classifier=head.state_dict(),arm=arm,seed=42,steps=1000,initial_sha256=ih,batch_sha256=bh,base_sha256=sha(basepath)),path)
  info=dict(arm=arm,seed=42,steps=1000,initial_sha256=ih,batch_sha256=bh,base_sha256=sha(basepath),checkpoint_sha256=sha(path),trainable_parameters=sum(p.numel() for p in params),trace=trace);summaries.append(info);(OUT/f'development_42_{arm}_training_public.json').write_text(json.dumps(info,indent=2),encoding='utf-8');print('PROTOTYPE_MODEL_COMPLETE',arm,flush=True)
 assert len(set(initial))==1 and before==tensor_hash(base.state_dict())
 (OUT/'training_audit_public.json').write_text(json.dumps(dict(status='COMPLETE_SEED42',models=6,frozen_E0=True,frozen_backbone_unchanged=True,matched_initialization=True,matched_batches=True,seed=42,random_code_rank=int(np.linalg.matrix_rank(code)),prototype_rank=int(np.linalg.matrix_rank(proto)),targets_sha256=sha(PRIVATE/'development_targets_private.npz'),formal_query_scores_read=0),indent=2),encoding='utf-8')
if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
