from context import SEED
import json,time,hashlib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from context import SOURCE,PRIVATE,OUT,CACHE,FOLDS,ARMS,lock,digest,sha,tensor_hash
from objective import Predictor,grouped_huber

def run():
 spec=lock();audit=json.loads((OUT/'target_audit_public.json').read_text());assert audit['status']=='PASS'
 d=np.load(SOURCE/'acc_private.npz');ref=np.load(CACHE/'reference_embeddings_private.npz')['embeddings']
 for fold in range(3):
  path=PRIVATE/f'targets_fold{fold}_private.npz';assert sha(path)==audit['folds'][fold]['target_cache_sha256']
  with np.load(path) as f:c={k:f[k] for k in f.files}
  ii=c['indices'];norm=np.load(CACHE/f'normalization_fold{fold}_private.npz');x=torch.tensor((d['acc'][ii]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vm=torch.tensor(d['valid'][ii]);target=torch.tensor(c['target']);mask=torch.tensor(c['mask']);embedding=torch.tensor(ref[fold]);batchhash=hashlib.sha256(c['batches'].tobytes()).hexdigest()
  for arm in ARMS:
   targetpath=PRIVATE/f'predictor_fold{fold}_{arm}_private.pt'
   if targetpath.exists():
    s=torch.load(targetpath,weights_only=True);assert s['steps']==500 and s['protocol_sha256']==digest(spec);continue
   torch.manual_seed(SEED);model=Predictor(arm);ih=tensor_hash(model.state_dict());model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);donorarm={'W4':'P4','W5':'P5'}.get(arm,arm);donor=c[donorarm+'_donor'] if donorarm in ['P4','P5'] else np.arange(len(ii));trace=[];start=time.perf_counter()
   print('PREDICTOR_STARTED',fold,arm,flush=True)
   for step,batch in enumerate(c['batches']):
    optimizer.zero_grad();pred=model(embedding[batch]) if arm=='P2' else model(x[batch],vm[batch]);truth=target[donor[batch]];loss=grouped_huber(pred,truth,mask[batch],weighted=arm.startswith("W"));assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1));optimizer.step()
    if (step+1)%100==0:
     good=mask[batch];row=dict(step=step+1,Huber=float(loss.detach()),MSE=float((pred.detach()[good]-truth[good]).square().mean()),gradient_norm_before_clip=gn,output_variance=float(pred.detach().var(0).mean()),elapsed_s=time.perf_counter()-start);trace.append(row);print('PREDICTOR_TRAIN',fold,arm,step+1,round(row['elapsed_s'],1),flush=True)
   torch.save(dict(model=model.state_dict(),steps=500,fold=fold,arm=arm,seed=SEED,protocol_sha256=digest(spec),initial_sha256=ih,batch_sha256=batchhash),targetpath)
   public=dict(arm=arm,fold=fold,steps=500,seed=SEED,parameters=sum(p.numel() for p in model.parameters()),initial_sha256=ih,batch_sha256=batchhash,checkpoint_sha256=sha(targetpath),target_cache_sha256=sha(path),trace=trace,query_Audio_reads=0)
   (OUT/f'predictor_fold{fold}_{arm}_training_public.json').write_text(json.dumps(public,indent=2),encoding='utf-8');print('PREDICTOR_COMPLETE',fold,arm,flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
