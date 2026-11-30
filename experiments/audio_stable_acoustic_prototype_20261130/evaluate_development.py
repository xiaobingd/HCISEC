import json,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from audit_prototypes import SOURCE,PRIVATE,OUT,ROOT,sha
from context import IdentityEncoder,DEV
from objective import Predictor
from evaluate import metrics
from verify import independent_metrics
from statistics import paired

def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def score(z,p):return np.einsum('nd,ud->nu',z.astype('float64'),p.astype('float64'),optimize=False)
def margin(s):
 out=np.empty_like(s)
 for uid in range(10):out[:,uid]=s[:,uid]-np.delete(s,uid,axis=1).max(1)
 return out

def run():
 assert json.loads((OUT/'training_audit_public.json').read_text())['status']=='COMPLETE_SEED42'
 d=np.load(SOURCE/'acc_private.npz');ii=np.flatnonzero(np.isin(d['word'],DEV));assert len(ii)==197;u,w=d['user'][ii],d['word'][ii];norm=np.load(SOURCE/'normalization_development_private.npz');x=torch.tensor((d['acc'][ii]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vm=torch.tensor(d['valid'][ii]);basepath=ROOT/'outputs/vr261119_10x40_raw_acc/phonetic_aware_contrastive_v2_20261130/development_42_B0_private.pt';s=torch.load(basepath,weights_only=True);base=IdentityEncoder(12);base.load_state_dict(s['model']);base.eval()
 with torch.inference_mode():e=np.concatenate([base(x[j],vm[j]).numpy() for j in np.array_split(np.arange(len(ii)),6)]).astype('float64')
 groups={'E0':e};hashes={'E0':sha(basepath)};readout=[];train_target=np.load(PRIVATE/'development_targets_private.npz')
 for arm in ['E1','E2','E3','E4','E5','E6']:
  path=PRIVATE/f'development_42_{arm}_private.pt';s=torch.load(path,weights_only=True);assert s['base_sha256']==hashes['E0'];branch=Predictor('P3');branch.load_state_dict(s['branch']);branch.eval()
  with torch.inference_mode():r=np.concatenate([branch(x[j],vm[j]).numpy() for j in np.array_split(np.arange(len(ii)),6)]).astype('float64')
  groups[arm+'_branch']=unit(r);groups[arm]=unit(np.concatenate([e,.5*unit(r)],1));hashes[arm]=sha(path)
  classifier=s['classifier']['weight'].numpy().astype('float64');classification=groups[arm]@unit(classifier).T
  for uid in range(1,11):
   mask=u==uid;readout.append(dict(arm=arm,user=uid,development_identity_classification_accuracy=float(np.mean(classification[mask].argmax(1)==uid-1)),MSE_to_train_full_acoustic_prototype=float(np.mean((r[mask]-train_target['prototype'][uid-1])**2)),interpretation='knownidentity diagnostic,not Audio prediction groundtruth on developer words'))
 np.savez_compressed(PRIVATE/'development_embeddings_private.npz',indices=ii,**groups)
 payload={};tasks=[]
 for fold in range(4):
  reg=np.array([[j for word in [DEV[(fold+2)%4],DEV[(fold+3)%4]] for j in np.flatnonzero((u==uid)&(w==word))[:2]] for uid in range(1,11)]);cal=np.flatnonzero(w==DEV[(fold+1)%4]);query=np.flatnonzero(w==DEV[fold]);assert reg.shape==(10,4) and set(w[reg].ravel()).isdisjoint(w[query]) and set(w[cal]).isdisjoint(w[query]);tasks.append((reg,cal,query))
  for arm,z in groups.items():
   p=unit(z[reg].mean(1));cs=score(z[cal],p);payload[f'proto_{fold}_{arm}']=p
   for backend,ss in [('cosine',cs),('margin',margin(cs))]:payload[f'tau_{fold}_{arm}_{backend}']=np.array([(np.quantile(ss[u[cal]==uid,uid-1],.1)+np.quantile(ss[u[cal]!=uid,uid-1],.95))/2 for uid in range(1,11)])
 lp=PRIVATE/'threshold_lock_private.npz';mp=OUT/'threshold_lock_public.json'
 if mp.exists():
  old=np.load(lp);assert json.loads(mp.read_text())['checkpoint_sha256']==hashes
  for k,v in payload.items():assert np.array_equal(v,old[k])
 else:
  np.savez_compressed(lp,**payload);mp.write_text(json.dumps(dict(locked_unix=time.time(),threshold_count=1040,checkpoint_sha256=hashes,lock_sha256=sha(lp),query_scores_computed_before_lock=0),indent=2),encoding='utf-8')
 rows=[];errors=[]
 for fold,(reg,cal,query) in enumerate(tasks):
  for arm,z in groups.items():
   qs=score(z[query],payload[f'proto_{fold}_{arm}'])
   for backend,ss in [('cosine',qs),('margin',margin(qs))]:
    tau=payload[f'tau_{fold}_{arm}_{backend}'];np.savez_compressed(PRIVATE/f'scores_{fold}_{arm}_{backend}_private.npz',indices=ii[query],scores=ss)
    for uid in range(1,11):
     m=metrics(u[query]==uid,ss[:,uid-1],tau[uid-1]);ind=independent_metrics(u[query]==uid,ss[:,uid-1],tau[uid-1]);errors.extend(abs(m[k]-ind[k]) for k in ind);rows.append(dict(seed=42,fold=fold,word=DEV[fold],user=uid,arm=arm,backend=backend,**m))
 summary=[]
 for backend in ['cosine','margin']:
  for arm in groups:
   rr=[r for r in rows if r['arm']==arm and r['backend']==backend];summary.append(dict(arm=arm,backend=backend,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC']}))
 assert max(errors)<1e-10
 result=dict(status='COMPLETE_SEED42_DEVELOPMENT',summary=summary,per_fold_word_user=rows,classification_and_prototype_readout_diagnostics=readout,comparisons=paired(rows,'arm','E2',['E0','E1','E3','E4','E5','E6'],['EER','HTER','FAR','FRR','AUC'],'margin'),independent_metric_fields=len(errors),independent_metric_max_error=max(errors),query_Audio_reads=0,formal_query_scores_read=0,K=4,windows=197)
 (OUT/'development_results_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8');look={r['arm']:r for r in summary if r['backend']=='margin'};checks=[]
 for c in ['E0','E1','E3','E4','E5']:
  checks.append(dict(control=c,EER_improvement=look[c]['EER']-look['E2']['EER'],HTER_improvement=look[c]['HTER']-look['E2']['HTER'],passed=look['E2']['EER']<=look[c]['EER']-(0 if c=='E5' else .001) and look['E2']['HTER']<=look[c]['HTER']))
 passed=all(c['passed'] for c in checks);(OUT/'development_gate_public.json').write_text(json.dumps(dict(passed=passed,checks=checks,further_seeds_allowed=passed,formal_allowed=False),indent=2),encoding='utf-8');print('DEVELOPMENT_SUMMARY',json.dumps([r for r in summary if r['backend']=='margin' and '_branch' not in r['arm']]),flush=True);print('DEVELOPMENT_GATE',passed,flush=True)
if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
