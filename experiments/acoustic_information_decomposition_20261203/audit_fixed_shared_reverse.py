"""Frozen shared G0 and registration-only reverse adaptation audit."""
import copy,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_curve,roc_auc_score
from threadpoolctl import threadpool_limits
import cycle_matched_cpu as shared
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/fixed_shared_reverse_audit_20261207'
PRIVATE=ROOT/'work/fixed_shared_reverse_audit_20261207'
def digest(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()
def metrics(y,s,tau):
 far=float(np.mean(s[~y]>=tau));frr=float(np.mean(s[y]<tau))
 fp,tp,_=roc_curve(y,s);fn=1-tp;k=np.argmin(abs(fp-fn))
 return dict(FAR=far,FRR=frr,HTER=(far+frr)/2,EER=float((fp[k]+fn[k])/2),AUC=float(roc_auc_score(y,s)))
def main():
 OUT.mkdir(exist_ok=True);PRIVATE.mkdir(exist_ok=True)
 torch.set_num_threads(4)
 d=np.load(shared.SOURCE/'acc_private.npz')
 ref=np.load(shared.CACHE/'reference_embeddings_private.npz')
 idx=ref['indices'];users=d['user'];words=d['word']
 raw=d['acc'].reshape(-1,3,49,146)
 x=F.interpolate(torch.from_numpy(raw[:,:,:,4:-4]),size=(40,32),mode='bilinear',align_corners=True)
 valid=np.load(shared.OUT/'fit_audio_spectra_private.npz')['valid']
 rows=[];checks=[];evidence=[]
 for fold,held in enumerate(shared.FOLDS):
  train=idx[~np.isin(words[idx],held)&valid]
  fitwords=np.unique(words[train])
  mu=x[train].mean((0,2,3),keepdim=True)
  sd=3*x[train].std((0,2,3),keepdim=True).clamp_min(1e-6)
  a=((x-mu)/sd).clamp(-1,1)
  ckpath=shared.OUT/f's42_f{fold}_w10_n200_private.pt'
  ck=torch.load(ckpath,map_location='cpu',weights_only=True)
  g,f0=shared.Generator(3,1).eval(),shared.Generator(1,3).eval()
  g.load_state_dict(ck['G']);f0.load_state_dict(ck['F'])
  for net in [g,f0]:
   for p in net.parameters():p.requires_grad_(False)
  eligible=~np.isin(words,fitwords)
  reg=[];cal=[];query=[]
  for u in range(1,11):
   for w in np.unique(words[eligible]):
    cell=np.flatnonzero(eligible&(users==u)&(words==w))
    cell=cell[np.argsort(d['ordinal'][cell],kind='stable')]
    if len(cell)<4:continue
    reg.extend(cell[:2]);cal.append(cell[2]);query.extend(cell[3:])
  reg,cal,query=map(np.array,[reg,cal,query])
  assert not np.intersect1d(reg,np.r_[cal,query]).size
  assert not np.intersect1d(train,np.r_[reg,cal,query]).size
  with torch.inference_mode():
   predicted=torch.cat([g(z) for z in a.split(64)])
   background=torch.cat([f0(z) for z in predicted.split(64)])
  eval_idx=np.r_[cal,query]
  eb=(a[eval_idx]-background[eval_idx]).abs().mean((1,2,3)).numpy()
  scores=np.empty((len(eval_idx),10))
  for owner in range(1,11):
   torch.manual_seed(4200+owner+100*fold)
   f=copy.deepcopy(f0).train()
   for p in f.parameters():p.requires_grad_(True)
   opt=torch.optim.Adam(f.parameters(),lr=2e-4,betas=(.5,.999))
   own=reg[users[reg]==owner];rng=np.random.default_rng(4200+owner+100*fold)
   history=[]
   for step in range(100):
    ids=rng.choice(own,min(16,len(own)),replace=False)
    loss=F.l1_loss(f(predicted[ids]),a[ids])
    opt.zero_grad();loss.backward();opt.step()
    if step in [0,99]:history.append(float(loss.detach()))
   f.eval()
   with torch.inference_mode():
    personal=torch.cat([f(predicted[ii]) for ii in np.array_split(eval_idx,max(1,int(np.ceil(len(eval_idx)/64))))])
    ep=(a[eval_idx]-personal).abs().mean((1,2,3)).numpy()
   scores[:,owner-1]=eb-ep
   torch.save(dict(F=f.state_dict(),owner=owner,fold=fold,steps=100),PRIVATE/f'f{fold}_u{owner:02}_private.pt')
   ycal=users[cal]==owner
   tau=float(np.nextafter(np.quantile(scores[:len(cal),owner-1][~ycal],.95,method='higher'),np.inf))
   y=users[query]==owner;s=scores[len(cal):,owner-1]
   wrong=scores[len(cal):,owner-1]
   rows.append(dict(fold=fold,user=owner,registration_n=len(own),genuine_queries=int(y.sum()),impostor_trials=int((~y).sum()),**metrics(y,s,tau),genuine_delta_mean=float(s[y].mean()),impostor_delta_mean=float(s[~y].mean()),training_loss=history))
   print('DONE',fold,owner,rows[-1]['AUC'],flush=True)
  # Fixed identity derangement keeps query observations and score distribution intact.
  controls=[]
  for owner in range(1,11):
   y=users[query]==owner;s=scores[len(cal):,owner%10]
   controls.append(float(roc_auc_score(y,s)))
  evidence.append(dict(fold=fold,correct_AUC=float(np.mean([r['AUC'] for r in rows if r['fold']==fold])),wrong_identity_AUC=float(np.mean(controls))))
  np.savez_compressed(PRIVATE/f'fold{fold}_scores_private.npz',scores=scores,cal=cal,query=query,registration=reg)
  checks.append(dict(fold=fold,checkpoint_sha256=digest(ckpath),shared_fit_words=fitwords.tolist(),audit_words=np.unique(words[query]).tolist(),shared_train_overlap=0,registration_cal_query_overlap=0,query_Audio_reads=0))
 summary={k:float(np.mean([r[k] for r in rows])) for k in ['AUC','EER','FAR','FRR','HTER']}
 peruser=[dict(user=u,**{k:float(np.mean([r[k] for r in rows if r['user']==u])) for k in summary}) for u in range(1,11)]
 result=dict(summary=summary,per_user=peruser,fold_user_results=rows,identity_controls=evidence,checks=checks,protocol=dict(shared_seed=42,shared_steps=200,adaptation_steps=100,registration_per_word=2,calibration_per_word=1,query='remaining repetitions; cells with >=4 samples',query_ACC_only=True,adaptation='ACC cycle L1 only; G0 frozen; Fu initialized from F0',legacy_shared_audio_interpretation_hz=44100,new_audio_reads=0,physical_sync_verified=False,scope='mechanism audit; shared fit words excluded; repeated folds share participants and queries',shared_registration_users_known=True))
 (OUT/'results_public.json').write_text(json.dumps(result,indent=2))
 lines=['# 固定共享 G0 的个人反向映射审计','','历史共享模型为每折200步、seed42，曾使用44.1 kHz解释的Audio前端。本轮不读取Audio，仅固定G0、从F0初始化Fu，使用注册ACC循环L1适配100步。每折排除共享训练8词，其余可用词每人每词2条注册、1条校准、剩余查询，至少4条的单元纳入。仅按样本数筛选。','','校准阈值为异人delta的95%分位数。delta=共享绝对重建误差−个人绝对重建误差，越大越倾向接受。所有人均为共享模型已知身份，结果属于机制探索。三折用户和部分查询重复，不能当成30位独立受试者。','','|用户|AUC|EER%|FAR%|FRR%|HTER%|','|---|---:|---:|---:|---:|---:|']
 for r in peruser:
  lines.append('|'+ '|'.join([f"U{r['user']:02}",f"{r['AUC']:.4f}"]+[f"{100*r[k]:.2f}" for k in ['EER','FAR','FRR','HTER']])+'|')
 lines+=['','总体宏平均 '+json.dumps(summary),'','正确对应和错配身份对照 '+json.dumps(evidence),'','本轮只检查重建优势是否有身份选择性，未比较与纯ACC的互补收益，也未验证新用户泛化。逐样本分数和权重留在私有目录。']
 (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps(summary),flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=4):main()

