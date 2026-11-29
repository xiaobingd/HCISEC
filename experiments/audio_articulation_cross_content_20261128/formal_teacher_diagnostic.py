"""Training-subset soft-teacher routing diagnostic; no query Audio or supervision."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from formal_train import ROOT,SOURCE,PRIVATE,OUT,SEEDS,FIT
from formal_evaluate import inputs,load_model
from audit import GROUPS

def main():
 data,x,valid=inputs();fit=np.flatnonzero(np.isin(data['word'],FIT))
 teacher=np.load(SOURCE/'teacher_private.npz');assert np.array_equal(teacher['indices'],fit)
 p=teacher['posterior'];vm=teacher['valid'];vocab=json.loads((ROOT/'.runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json').read_text(encoding='utf-8'))
 M=np.zeros((392,5),dtype='float32')
 for c,tokens in enumerate(GROUPS):
  for token in tokens:
   if token in vocab:M[vocab[token],c]=1
 mass=p[...,1:].sum(-1);q=np.divide(p,mass[...,None],out=np.zeros_like(p),where=mass[...,None]>0);q[...,0]=0
 a=q@M;b=a.sum(-1);r=np.divide(a,b[...,None],out=np.zeros_like(a),where=b[...,None]>0);weight=mass*q[...,1:].max(-1)*b*vm*(mass>=.001)
 rows=[]
 for seed in SEEDS:
  for arm in ['A1','A2','A3','A4']:
   model,_,_=load_model(seed,arm);pred=[]
   with torch.inference_mode():
    for jj in np.array_split(np.arange(len(fit)),20):
     _,logit,*_=model(x[fit[jj]],valid[fit[jj]],.5);pred.append(logit.argmax(-1).numpy())
   pred=np.concatenate(pred);conf=np.zeros((5,5))
   for c in range(5):
    for d in range(5):conf[c,d]=np.sum(weight*r[...,c]*(pred==d))
   recall=np.diag(conf)/np.maximum(conf.sum(1),1e-12);dist=np.bincount(pred.flatten(),weights=weight.flatten(),minlength=5)/weight.sum()
   rows.append(dict(seed=seed,arm=arm,training_windows=818,soft_teacher_confusion=conf.tolist(),soft_teacher_macro_recall=float(recall.mean()),
    predicted_weighted_distribution=dist.tolist(),maximum_class_share=float(dist.max())))
 (OUT/'formal_training_teacher_diagnostic_public.json').write_text(json.dumps(dict(rows=rows,scope='training-only automatic soft proxies,not human phonetic truth;not a selection criterion',query_Audio_reads=0),indent=2),encoding='utf-8')
 print('FORMAL_TRAINING_TEACHER_DIAGNOSTIC_COMPLETE',flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):main()
