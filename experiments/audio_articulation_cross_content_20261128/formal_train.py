"""Locked full16-word complement training; no enrollment/calibration/query optimization."""
import argparse,json,hashlib,time,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_phonetic_cross_content_20261127'))
from common import Student,crossword_supcon,template,shifted_posteriors
from train import batch_indices
from prepare_acc import OPT,DEV,REG,CAL,SHORT,LONG,CHINESE
from model import Complement
from audit import GROUPS
from train_development import tensor_hash
SOURCE=ROOT/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic'
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/articulation/formal'
OUT=ROOT/'outputs/vr261128_audio_articulation_cross_content'
SEEDS=[42,43,44]
ARMS=['A0','A1','A2','A3','A4']
FIT=OPT+DEV

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def protocol():
 return dict(status='LOCKED_BEFORE_FORMAL_TRAINING_AND_QUERY_SCORING',study='articulation_complement_formal',
  seeds=SEEDS,arms=dict(A0='frozen pureACC192',A1='same256 complement,noAudio',A2='dictionary fixed-time manner',A3='correctAudio manner',A4='joint time-permuted Audio manner and weights'),
  fit_words=FIT,registration_words=REG,calibration_words=CAL,query_words=dict(english_short=SHORT,english_long=LONG,chinese=CHINESE),
  users=list(range(1,11)),K=12,query_windows=913,query_families=dict(english_short=241,english_long=333,chinese=339),
  frontend='immutable rawhardwareACC147x146 logpower10..490Hz;3second nonoverlap IMU-origin windows;training-only channel normalization',
  model='frozen192base + self-routed five-manner residual64;concat thenL2',gamma=.5,
  stage1=dict(steps=500,identity='CEscale16+.1crosswordSupCon',auxiliary_weight=1.),
  stage2=dict(steps=1000,identity='hardestImpostorHingeMargin.2+.1crosswordSupCon',auxiliary_weight=.1,
    support='2words x2windows',query='different2words x2windows;all9identities negatives'),
  batch='80=10users x4commonwords x2distinctwindows;identical per seed across arms',
  optimizer='AdamW lr.0003 wd.01 clip1 float32 CPU;no augmentation',centers='EMA.95 detached,equal-user;final reestimate fit only',
  teacher='frozen allowed16word cache;nonblank conditional whole-token5manner;exclude mixedIPA el;confidence=mass*maxConditional*mappedMass*valid*(mass>=.001)',
  balancing='trainingonly frequency floor.01 inverse sqrt,maxratio5,mean1',
  thresholds='all150 locked before any formal query; (genuineCalQ10+all9ImpostorCalQ95)/2;linear quantiles',
  primary='English short/long equal-family,then equal-user,then seed mean',
  statistics='A3-A0/A1/A2/A4;10user clusters;10000bootstrap;1024exactsignflips;Holm4;other metrics descriptive',
  scope='closedset10knownidentities;historical query pool exploratory,not new blind test',
  query_Audio_reads=0,Audio_registration_reads=0,all_users_and_queries_retained=True,
  data_sha256=sha(SOURCE/'acc_private.npz'),teacher_sha256=sha(SOURCE/'teacher_private.npz'),
  mapping_sha256=sha(OUT/'mapping_public.json'),development_sha256=sha(OUT/'development_diagnostic_public.json'),
  baseline_checkpoints={str(s):sha(SOURCE/f'final_{s}_T0_private.pt') for s in SEEDS})

def lock():
 PRIVATE.mkdir(parents=True,exist_ok=True)
 spec=protocol();path=OUT/'formal_protocol_public.json'
 if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==spec
 else:path.write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
 data=np.load(SOURCE/'acc_private.npz');u,w=data['user'],data['word'];fit=np.flatnonzero(np.isin(w,FIT))
 assert len(u)==2179 and len(set(data['sample_id']))==2179 and len(fit)==818
 assert len(np.flatnonzero(np.isin(w,SHORT+LONG+CHINESE)))==913
 reg=data['registration_indices'];assert reg.shape==(10,12) and len(set(reg.ravel()))==120
 assert np.isin(w[reg],REG).all() and np.array_equal(u[reg],np.repeat(np.arange(1,11)[:,None],12,axis=1))
 roles=[FIT,REG,CAL,SHORT,LONG,CHINESE];assert sorted(sum(roles,[]))==list(range(40))
 norm=np.load(SOURCE/'normalization_final_private.npz');assert np.array_equal(norm['fit_indices'],fit)
 np.savez_compressed(PRIVATE/'normalization_private.npz',mean=norm['mean'],std=norm['std'],fit_indices=fit)
 audit=dict(status='PASS',samples=2179,unique_samples=2179,training_windows=len(fit),registration_windows=120,
  calibration_windows=int(np.isin(w,CAL).sum()),query_windows=913,identities=10,role_word_overlap=0,
  data_sha256=spec['data_sha256'],normalization_source_sha256=sha(SOURCE/'normalization_final_private.npz'),
  baseline_source_preserved=True,protocol_sha256=digest(spec))
 (OUT/'formal_input_audit_public.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 return data,norm,fit,spec

def train(seeds,threads):
 torch.set_num_threads(threads);data,norm,fit,spec=lock();u,w=data['user'],data['word']
 # Only fit input rows enter training; indices remap all batches into this array.
 x=torch.tensor((data['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(data['valid'][fit])
 inverse_fit=np.full(len(u),-1,dtype=int);inverse_fit[fit]=np.arange(len(fit))
 labels=torch.tensor(u[fit]-1,dtype=torch.long);words=torch.tensor(w[fit],dtype=torch.long)
 cache=np.load(SOURCE/'teacher_private.npz');assert np.array_equal(cache['indices'],fit)
 q=cache['posterior'];mask=cache['valid'];assert q.shape==(818,146,392)
 vocab=json.loads((ROOT/'.runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json').read_text(encoding='utf-8'))
 M=np.zeros((392,5),dtype='float32')
 for c,phones in enumerate(GROUPS):
  for phone in phones:
   if phone in vocab:M[vocab[phone],c]=1
 lex=json.loads((ROOT/'outputs/vr261127_audio_phonetic_cross_content/lexicon_public.json').read_text(encoding='utf-8'))['lexicon']
 dictionary=np.zeros_like(q);dm=np.zeros_like(mask)
 for j,i in enumerate(fit):dictionary[j],dm[j]=template(lex[str(w[i])]['ids'],392)
 def coarse(p,vm):
  mass=p[...,1:].sum(-1);cond=np.divide(p,mass[...,None],out=np.zeros_like(p),where=mass[...,None]>0);cond[...,0]=0
  a=cond@M;b=a.sum(-1);r=np.divide(a,b[...,None],out=np.zeros_like(a),where=b[...,None]>0)
  weight=mass*cond[...,1:].max(-1)*b*vm*(mass>=.001)
  freq=(r*weight[...,None]).sum((0,1))/weight.sum();alpha=np.maximum(freq,.01)**-.5;alpha=np.minimum(alpha,alpha.min()*5);alpha/=alpha.mean()
  return tuple(torch.tensor(a) for a in (r,weight,alpha))
 for seed in seeds:
  wrong,_,_=shifted_posteriors(q,mask,seed)
  targets={'A2':coarse(dictionary,dm),'A3':coarse(q,mask),'A4':coarse(wrong,mask)}
  assert torch.allclose((targets['A3'][0]*targets['A3'][1][...,None]).sum(1),
   (targets['A4'][0]*targets['A4'][1][...,None]).sum(1),atol=2e-4)
  assert torch.allclose(targets['A3'][2],targets['A4'][2],atol=1e-5)
  batches_global=batch_indices(u,w,FIT,seed,1500);batches=inverse_fit[batches_global];assert batches.min()>=0
  batchhash=hashlib.sha256(batches_global.tobytes()).hexdigest()
  saved=torch.load(SOURCE/f'final_{seed}_T0_private.pt',weights_only=True);assert saved['steps']==1000 and saved['stage']=='final' and saved['seed']==seed
  initial=None
  for arm in ARMS[1:]:
   path=PRIVATE/f'final_{seed}_{arm}_private.pt'
   if path.exists():
    old=torch.load(path,weights_only=True);assert old['protocol_sha256']==digest(spec) and old['steps']==1500
    print('FORMAL_REUSED',seed,arm,flush=True);continue
   torch.manual_seed(seed);base=Student(392,16);base.load_state_dict(saved['model']);model=Complement(base);model.train()
   frozen=tensor_hash(model.base.state_dict());init=tensor_hash(model.state_dict())
   if initial is None:initial=init
   assert initial==init
   opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003,weight_decay=.01)
   trace=[];began=time.perf_counter();max_route_gradient=0.
   print('FORMAL_STARTED',seed,arm,flush=True)
   for step,ii in enumerate(batches):
    opt.zero_grad();z,logits,h,route,zb,za=model(x[ii],valid[ii],.5);sup=crossword_supcon(z,labels[ii],words[ii])
    if step<500:identity=F.cross_entropy(16*z@F.normalize(model.classifier.weight,dim=1).T,labels[ii])+.1*sup
    else:
     chunk=z.reshape(10,4,2,256);proto=F.normalize(chunk[:,:2].reshape(10,4,256).mean(1),dim=1)
     query=chunk[:,2:].reshape(40,256);score=query@proto.T;y=torch.arange(10).repeat_interleave(4)
     genuine=score[torch.arange(40),y];hard=score.masked_fill(F.one_hot(y,10).bool(),-1e4).max(1).values
     identity=F.relu(.2+hard-genuine).mean()+.1*sup
    art=z.sum()*0
    if arm!='A1':
     rr,ww,aa=targets[arm];weighted=rr[ii]*aa
     art=-(weighted*logits.log_softmax(-1)).sum(-1).mul(ww[ii]).sum()/(weighted.sum(-1)*ww[ii]).sum().clamp_min(1e-12)
    loss=identity+(1. if step<500 else .1)*art;assert torch.isfinite(loss);loss.backward()
    assert all(p.grad is None for p in model.base.parameters())
    max_route_gradient=max(max_route_gradient,float(model.router.weight.grad.norm()))
    torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();model.update_centers(h.detach(),route.detach(),labels[ii])
    if (step+1)%100==0:
     row=dict(step=step+1,identity=float(identity.detach()),articulation=float(art.detach()),route_gradient=float(model.router.weight.grad.norm()),elapsed_s=time.perf_counter()-began)
     trace.append(row);print('FORMAL_PROGRESS',seed,arm,json.dumps(row),flush=True)
   assert tensor_hash(model.base.state_dict())==frozen and max_route_gradient>0
   model.eval();num=torch.zeros(10,5,64);den=torch.zeros(10,5)
   with torch.inference_mode():
    for ii in np.array_split(np.arange(len(fit)),20):
     _,_,h,r,_,_=model(x[ii],valid[ii])
     for uid in range(10):
      take=labels[ii]==uid
      if take.any():num[uid]+=torch.einsum('btc,btd->cd',r[take],h[take]);den[uid]+=r[take].sum((0,1))
    assert (den>0).all();model.centers.copy_((num/den[...,None]).mean(0));model.center_support.copy_(den.mean(0))
   payload=dict(model=model.state_dict(),seed=seed,arm=arm,steps=1500,fit_words=FIT,protocol_sha256=digest(spec),gamma=.5,base_sha256=frozen,
    initial_sha256=init,batch_sha256=batchhash,trace=trace)
   torch.save(payload,path)
   public=dict(seed=seed,arm=arm,steps=1500,fit_words=FIT,protocol_sha256=digest(spec),base_frozen=True,base_sha256_before=frozen,
    base_sha256_after=tensor_hash(model.base.state_dict()),initial_sha256=init,batch_sha256=batchhash,checkpoint_sha256=sha(path),
    centers_sha256=hashlib.sha256(model.centers.numpy().tobytes()).hexdigest(),centers_fit_windows=len(fit),centers_equal_users=10,
    max_router_gradient=max_route_gradient,trace=trace,elapsed_s=time.perf_counter()-began)
   (OUT/f'formal_{seed}_{arm}_training_public.json').write_text(json.dumps(public,indent=2),encoding='utf-8')
   print('FORMAL_MODEL_COMPLETE',seed,arm,public['elapsed_s'],flush=True)
 print('FORMAL_TRAINING_COMPLETE',seeds,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);p.add_argument('--threads',type=int,default=4);args=p.parse_args()
 assert set(args.seeds)<=set(SEEDS)
 with threadpool_limits(limits=args.threads):train(args.seeds,args.threads)
