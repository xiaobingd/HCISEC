"""Development-only authentication and five-way soft-teacher routing diagnostics."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/audio_phonetic_cross_content_20261127'))
from common import Student
from evaluate import metrics,normalize
from prepare_acc import DEV
from model import Complement
from audit import GROUPS

def main():
 torch.set_num_threads(2);source=ROOT/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic';private=ROOT/'outputs/vr261119_10x40_raw_acc/articulation';out=ROOT/'outputs/vr261128_audio_articulation_cross_content'
 data=np.load(source/'acc_private.npz');norm=np.load(private/'development_normalization_private.npz');u,w=data['user'],data['word'];ii=np.flatnonzero(np.isin(w,DEV));x=torch.tensor((data['acc'][ii]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(data['valid'][ii]);uu,ww=u[ii],w[ii]
 cache=np.load(source/'teacher_private.npz');lookup={int(i):j for j,i in enumerate(cache['indices'])};p=cache['posterior'][[lookup[int(i)] for i in ii]];vm=cache['valid'][[lookup[int(i)] for i in ii]]
 vocab=json.loads((ROOT/'.runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json').read_text(encoding='utf-8'));M=np.zeros((392,5),dtype='float32')
 for c,phones in enumerate(GROUPS):
  for phone in phones:
   if phone in vocab:M[vocab[phone],c]=1
 mass=p[...,1:].sum(-1);q=np.divide(p,mass[...,None],out=np.zeros_like(p),where=mass[...,None]>0);q[...,0]=0;a=q@M;b=a.sum(-1);r=np.divide(a,b[...,None],out=np.zeros_like(a),where=b[...,None]>0);weight=mass*q[...,1:].max(-1)*b*vm*(mass>=.001)
 rows=[]
 for arm in ['A0','A1','A2','A3','A4']:
  base=Student(392,12)
  if arm=='A0':base.load_state_dict(torch.load(source/'development_42_T0_private.pt',weights_only=True)['model']);model=base.eval()
  else:model=Complement(base);model.load_state_dict(torch.load(private/f'development_42_{arm}_private.pt',weights_only=True)['model']);model.eval()
  zs=[];routes=[]
  with torch.inference_mode():
   for batch in np.array_split(np.arange(len(ii)),5):
    if arm=='A0':zs.append(model(x[batch],valid[batch],auxiliary=False)[0].numpy())
    else:
     z,logits,*_=model(x[batch],valid[batch],.5);zs.append(z.numpy());routes.append(logits.softmax(-1).numpy())
  z=np.concatenate(zs);auth=[]
  for fold in range(4):
   rw=[DEV[(fold+2)%4],DEV[(fold+3)%4]];reg=np.array([[j for word in rw for j in np.flatnonzero((uu==user)&(ww==word))[:2]] for user in range(1,11)]);cal=np.flatnonzero(ww==DEV[(fold+1)%4]);query=np.flatnonzero(ww==DEV[fold]);proto=normalize(z[reg].mean(1));sc=z[cal]@proto.T;sq=z[query]@proto.T
   for user in range(1,11):
    tau=(np.quantile(sc[uu[cal]==user,user-1],.1)+np.quantile(sc[uu[cal]!=user,user-1],.95))/2;auth.append(dict(fold=fold,user=user,**metrics(uu[query]==user,sq[:,user-1],tau)))
  row=dict(arm=arm,EER=float(np.mean([r['EER'] for r in auth])),HTER=float(np.mean([r['HTER'] for r in auth])),per_fold_user=auth)
  if routes:
   route=np.concatenate(routes);pred=route.argmax(-1);conf=np.zeros((5,5))
   for c in range(5):
    for d in range(5):conf[c,d]=np.sum(weight*r[...,c]*(pred==d))
   recall=np.diag(conf)/np.maximum(conf.sum(1),1e-12);dist=np.bincount(pred.flatten(),weights=weight.flatten(),minlength=5)/weight.sum()
   row.update(soft_teacher_confusion=conf.tolist(),soft_teacher_macro_recall=float(recall.mean()),predicted_weighted_distribution=dist.tolist(),maximum_class_share=float(dist.max()))
  rows.append(row);print('DEVELOPMENT_DIAG',arm,row['EER'],row['HTER'],row.get('soft_teacher_macro_recall'),row.get('maximum_class_share'),flush=True)
 (out/'development_diagnostic_public.json').write_text(json.dumps(dict(status='COMPLETE_DEVELOPMENT_ONLY',gamma=.5,rows=rows,final_query_scores_read=0,formal_models_trained=0,labels='soft teacher proxies,not human articulation truth'),indent=2),encoding='utf-8')
if __name__=='__main__':
 with threadpool_limits(limits=2):main()
