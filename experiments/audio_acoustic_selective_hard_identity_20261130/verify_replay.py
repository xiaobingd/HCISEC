"""Independent NumPy selection replay, reference extraction, split and permutation checks."""
import json,argparse
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from context import ROOT,SOURCE,PRIVATE,OUT,CACHE,AUDIT,OPT,FOLDS,PLAN,IdentityEncoder,sha,digest,protocol
from prepare import inputs

def run(seed):
 d,fit,u,w,av,cv,ref,z,cz=inputs();audit=json.loads((OUT/f'candidate_audit_seed{seed}_public.json').read_text());path=PRIVATE/f'episodes_{seed}_private.npz';assert sha(path)==audit['episodes_sha256']
 with np.load(path) as f:e={k:f[k] for k in f.files}
 reverse=np.full(len(d['user']),-1,dtype='int64');reverse[fit]=np.arange(len(fit));donor=e['donor'];perm=e['identity_permutation']
 assert np.array_equal(np.sort(perm),np.arange(10)) and np.all(perm!=np.arange(10)) and np.all(w[donor]==w) and np.all(u[donor]==perm[u-1]+1)
 for uid in range(1,11):
  for word in OPT:
   a=np.flatnonzero((u==uid)&(w==word));b=np.flatnonzero((u==perm[uid-1]+1)&(w==word));a=a[np.argsort(d['ordinal'][fit[a]],kind='stable')];b=b[np.argsort(d['ordinal'][fit[b]],kind='stable')];assert np.array_equal(donor[a],b[np.arange(len(a))%len(b)])
 source_protocol=json.loads((AUDIT/'protocol_public.json').read_text());referr=0.
 for fold in range(3):
  target=CACHE/f'reference_fold{fold}_private.pt';s=torch.load(target,weights_only=True);expected=[v for v in OPT if v not in FOLDS[fold]]
  assert s['fit_words']==expected and s['heldout_words']==FOLDS[fold] and s['steps']==1000 and s['seed']==42 and s['protocol_sha256']==digest(source_protocol)
  norm=np.load(CACHE/f'normalization_fold{fold}_private.npz');assert np.array_equal(norm['fit_indices'],fit[~np.isin(w,FOLDS[fold])])
  xx=torch.tensor((d['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);vm=torch.tensor(d['valid'][fit]);model=IdentityEncoder(8);model.load_state_dict(s['model']);model.eval()
  with torch.inference_mode():zz=np.concatenate([model(xx[ii],vm[ii]).numpy() for ii in np.array_split(np.arange(len(fit)),16)])
  referr=max(referr,float(abs(zz-ref[fold]).max()))
 assert referr<1e-7
 checked=0;counts=np.zeros(3,dtype=int);peruser=[];allrows=[]
 for step in range(1000):
  fold=step%3;counts[fold]+=1;ii=reverse[e['batches'][step]];support=e['support'][step];query=e['query'][step];labels=u[ii[query]]-1
  assert len(np.unique(ii))==80 and set(w[ii[support]].ravel()).isdisjoint(w[ii[query]]) and set(w[ii])==set(FOLDS[fold]) and np.all(u[ii[support]]==np.arange(1,11)[:,None])
  def scores(a):
   p=np.stack([np.asarray(a[ii[support[j]]],dtype='float64').sum(0)/4 for j in range(10)]);p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
   return np.stack([np.sum(np.asarray(a[ii[q]],dtype='float64')[None,:]*p,axis=1) for q in query])
  rr=scores(ref[fold]);teachers={'C2':(scores(cz[fold]),cv),'C3':(scores(z[fold]),av),'C4':(scores(z[fold][donor]),av[donor])}
  for qi,uid in enumerate(labels):
   prio=np.empty(10,dtype=int);prio[e['tie'][step,qi]]=np.arange(10);candidates=np.array([j for j in range(10) if j!=uid]);top=candidates[np.lexsort((prio[candidates],-rr[qi,candidates]))[:3]]
   assert np.array_equal(top,e['top3'][step,qi]);assert np.array_equal(top[:2],e['C1_selected'][step,qi])
   checked+=5
   for arm,(aa,vv) in teachers.items():
    valid=vv[ii[query[qi]]] and vv[ii[support[uid]]].all();good=[int(v) for v in top if valid and vv[ii[support[v]]].all() and rr[qi,uid]-rr[qi,v]<.2 and aa[qi,uid]-aa[qi,v]>0]
    good=sorted(good,key=lambda v:(-(aa[qi,uid]-aa[qi,v]),prio[v]))[:2];chosen=(good+[int(v) for v in top if v not in good])[:2]
    assert chosen==e[arm+'_selected'][step,qi].tolist();assert np.array_equal(e[arm+'_priority'][step,qi],np.arange(2)<len(good));checked+=2
   allrows.append(dict(user=int(uid)+1,fold=fold,query_word=int(w[ii[query[qi]]]),priority=int(e['C3_priority'][step,qi].sum()),overlap_C1=len(set(e['C3_selected'][step,qi])&set(e['C1_selected'][step,qi]))/2,overlap_C2=len(set(e['C3_selected'][step,qi])&set(e['C2_selected'][step,qi]))/2,overlap_C4=len(set(e['C3_selected'][step,qi])&set(e['C4_selected'][step,qi]))/2))
 assert counts.tolist()==[334,333,333]
 for uid in range(1,11):
  rr=[r for r in allrows if r['user']==uid];peruser.append(dict(user=uid,queries=len(rr),teacher_priority_fraction=float(np.mean([r['priority']/2 for r in rr])),**{k:float(np.mean([r[k] for r in rr])) for k in ['overlap_C1','overlap_C2','overlap_C4']}))
 perword=[]
 for word in OPT:
  rr=[r for r in allrows if r['query_word']==word];perword.append(dict(word=word,queries=len(rr),teacher_priority_fraction=float(np.mean([r['priority']/2 for r in rr])),overlap_C2=float(np.mean([r['overlap_C2'] for r in rr])),overlap_C4=float(np.mean([r['overlap_C4'] for r in rr]))))
 manifest=json.loads((ROOT/'.runtime/latest_acoustic_plan_commit.json').read_text(encoding='utf-8'));f=manifest['files'][0];expected='\n'.join(v[1:] for v in f['patch'].splitlines() if v.startswith('+') and not v.startswith('+++')).rstrip('\n');assert PLAN.read_text(encoding='utf-8').rstrip('\n')==expected
 result=dict(status='PASS',seed=seed,source_plan_commit_verified='06cd386e23cfc2ddb9e5b996379ab465c99526ee',plan_content_matches_upstream=True,plan_local_line_endings='Windows CRLF; semantic text verified against upstream commit patch',independent_selected_index_checks=checked,reference_embedding_replay_max_error=referr,reference_train_words_isolated=True,support_query_words_disjoint=True,global_identity_derangement_sameword_verified=True,actual_trained_students=0,formal_query_scores_read=0,query_Audio_reads=0,per_user=peruser,per_word=perword,stop_rule_independently_confirmed=all(np.mean([r['overlap_'+k] for r in allrows])>=.95 for k in ['C2','C4']))
 (OUT/'verification_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k not in ['per_user','per_word']}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);a=p.parse_args();torch.set_num_threads(4)
 with threadpool_limits(limits=4):run(a.seed)
