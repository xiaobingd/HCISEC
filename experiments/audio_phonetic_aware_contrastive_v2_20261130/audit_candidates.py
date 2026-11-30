"""Full1000-batch frozen-reference Top16/Top8 audit; fail closed before auxiliary training."""
import json,hashlib
import numpy as np
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from context import SOURCE,PRIVATE,OUT,OPT,IdentityEncoder,lock,digest,sha,tensor_hash
from objective import candidate_pool,select_negatives

def newcounter():
 return dict(count=0,sameword=0,reference_sum=0.,rank_sum=0.,active=0,hinge_sum=0.,users=np.zeros(10,dtype=int),words=np.zeros(40,dtype=int),
  same_reference_sum=0.,cross_reference_sum=0.,same_active=0,cross_active=0)

def run(seed=42):
 spec=lock();d=np.load(SOURCE/'acc_private.npz');u,w=d['user'],d['word'];fit=np.flatnonzero(np.isin(w,OPT));uu,ww=u[fit],w[fit]
 desc=np.load(PRIVATE/'descriptors_development_private.npz');assert np.array_equal(desc['indices'],fit)
 h=desc['audio'];dictionary=desc['dictionary'];hp=h[desc['donor']];eligible=desc['common_eligible']
 basepath=PRIVATE/f'development_{seed}_B0_private.pt';saved=torch.load(basepath,weights_only=True);assert saved['steps']==1000 and saved['protocol_sha256']==digest(spec)
 model=IdentityEncoder(12);model.load_state_dict(saved['model']);model.requires_grad_(False);model.eval();before=tensor_hash(model.state_dict())
 norm=np.load(SOURCE/'normalization_development_private.npz');assert np.array_equal(norm['fit_indices'],fit)
 x=torch.tensor((d['acc'][fit]-norm['mean'][None,:,None])/norm['std'][None,:,None]);valid=torch.tensor(d['valid'][fit]);zz=[]
 with torch.inference_mode():
  for ii in np.array_split(np.arange(len(fit)),16):zz.append(model(x[ii],valid[ii]).numpy())
 e=np.concatenate(zz);reference=e@e.T;audio=h@h.T;dic=dictionary@dictionary.T;shuffled=hp@hp.T
 # Intra-user/same-word permutation is diagnostic only, never a training group.
 rng=np.random.default_rng(seed+8000);inside=np.arange(len(fit))
 for uid in range(1,11):
  for word in OPT:
   ii=np.flatnonzero((uu==uid)&(ww==word)&desc['audio_valid'])
   if len(ii)>1:inside[ii]=np.roll(ii,int(rng.integers(1,len(ii))))
 intrah=h[inside];intra=intrah@intrah.T
 cache=np.load(PRIVATE/f'sampling_development_{seed}_private.npz');batches,positive,tie=cache['batches'],cache['positive'],cache['tie_order']
 reverse=np.full(len(u),-1,dtype=int);reverse[fit]=np.arange(len(fit));batches=reverse[batches]
 output=dict(hard16=np.zeros((1000,80,16),dtype='uint8'),hard16_keep=np.zeros((1000,80,16),dtype=bool))
 counters={arm:newcounter() for arm in ['hard16','B1','B2','B3','B4']};pairs={a+'-'+b:[0.,0] for a,b in [('B1','B2'),('B1','B3'),('B1','B4'),('B2','B3'),('B2','B4'),('B3','B4')]}
 for arm in ['B1','B2','B3','B4']:output[arm+'_negative']=np.zeros((1000,80,8),dtype='uint8');output[arm+'_keep']=np.zeros((1000,80,8),dtype=bool)
 anchors_user=np.zeros(10,dtype=int);b3_active_user=np.zeros(10,dtype=int);b3_count_user=np.zeros(10,dtype=int);intra_overlap=[0.,0];neartied=0;usable=0;short16=0;short8=0
 def accumulate(counter,idx,keep,ii,rank,acc,ap):
  n=idx.numpy();k=keep.numpy();ridx=np.repeat(np.arange(80),n.shape[1])[k.flatten()];j=n[k];same=ww[ii][j]==ww[ii][ridx];r=acc[ridx,j];hinge=np.maximum(0,.2+r-ap[ridx])
  counter['count']+=len(j);counter['sameword']+=int(same.sum());counter['reference_sum']+=float(r.sum());counter['rank_sum']+=float(rank[ridx,j].sum());counter['active']+=int((hinge>0).sum());counter['hinge_sum']+=float(hinge.sum())
  counter['users']+=np.bincount(uu[ii][j]-1,minlength=10);counter['words']+=np.bincount(ww[ii][j],minlength=40)
  counter['same_reference_sum']+=float(r[same].sum());counter['cross_reference_sum']+=float(r[~same].sum());counter['same_active']+=int((hinge[same]>0).sum());counter['cross_active']+=int((hinge[~same]>0).sum())
  return ridx,hinge
 for step,ii in enumerate(batches):
  users=torch.tensor(uu[ii]);words=torch.tensor(ww[ii]);pool=candidate_pool(users,words,torch.tensor(eligible[ii]));order=torch.tensor(tie[step].astype('int64'));acc=reference[np.ix_(ii,ii)]
  hard,hkeep=select_negatives(torch.tensor(acc),pool,order,16);shared=torch.zeros_like(pool);shared.scatter_(1,hard,hkeep)
  output['hard16'][step]=hard.numpy();output['hard16_keep'][step]=hkeep.numpy();counts=hkeep.sum(1).numpy();good=counts>0;usable+=int(good.sum());short16+=int(((counts<16)&good).sum())
  anchors_user+=np.bincount(uu[ii][good]-1,minlength=10);ap=acc[np.arange(80),positive[step]];accumulate(counters['hard16'],hard,hkeep,ii,acc,acc,ap)
  bits={};rankmatrices={'B1':acc,'B2':dic[np.ix_(ii,ii)],'B3':audio[np.ix_(ii,ii)],'B4':shuffled[np.ix_(ii,ii)]}
  ar=rankmatrices['B3'];amax=np.where(shared.numpy(),ar,-np.inf).max(1);amin=np.where(shared.numpy(),ar,np.inf).min(1);neartied+=int(((amax-amin<=1e-6)&good).sum())
  for arm,rank in rankmatrices.items():
   neg,keep=select_negatives(torch.tensor(rank),shared,order,8);output[arm+'_negative'][step]=neg.numpy();output[arm+'_keep'][step]=keep.numpy()
   bits[arm]=torch.zeros_like(pool);bits[arm].scatter_(1,neg,keep)
   ridx,hinge=accumulate(counters[arm],neg,keep,ii,rank,acc,ap)
   if arm=='B3':
    b3_active_user+=np.bincount(uu[ii][ridx][hinge>0]-1,minlength=10);b3_count_user+=np.bincount(uu[ii][ridx]-1,minlength=10);short8+=int(((keep.sum(1).numpy()<8)&good).sum())
  for key in pairs:
   a,b=key.split('-');n=bits[a].sum(1);keep=n>0;pairs[key][0]+=float((((bits[a]&bits[b]).sum(1)/n.clamp_min(1))[keep]).sum());pairs[key][1]+=int(keep.sum())
  inn,ink=select_negatives(torch.tensor(intra[np.ix_(ii,ii)]),shared,order,8);ib=torch.zeros_like(pool);ib.scatter_(1,inn,ink);n=bits['B3'].sum(1);ok=n>0
  intra_overlap[0]+=float((((ib&bits['B3']).sum(1)/n.clamp_min(1))[ok]).sum());intra_overlap[1]+=int(ok.sum())
  if (step+1)%200==0:print('V2_CANDIDATE_AUDIT',step+1,flush=True)
 assert tensor_hash(model.state_dict())==before
 # Repeatability with anchor identity/word and candidate identity/word held fixed.
 repeated=[]
 for uid in range(1,11):
  correlations=[];variation=[]
  for word in OPT:
   anchors=np.flatnonzero((uu==uid)&(ww==word)&eligible)
   if len(anchors)<2:continue
   for other in range(1,11):
    if other==uid:continue
    for cw in OPT:
     candidates=np.flatnonzero((uu==other)&(ww==cw)&eligible)
     if len(candidates)<3:continue
     a=audio[anchors[0],candidates];b=audio[anchors[1],candidates];variation.append(float(a.std()))
     if a.ptp()>1e-6 and b.ptp()>1e-6:
      ra,rb=rankdata(a),rankdata(b);correlations.append(float(np.corrcoef(ra,rb)[0,1]))
  repeated.append(dict(user=uid,compared_fixed_identity_word_groups=len(variation),rank_comparable_groups=len(correlations),mean_within_group_cosine_std=float(np.mean(variation)) if variation else None,
   median_two_anchor_repeat_rank_correlation=float(np.median(correlations)) if correlations else None))
 overlap={key:v[0]/v[1] if v[1] else 1. for key,v in pairs.items()};b3=counters['B3'];reasons=[]
 if np.any(anchors_user==0):reasons.append('some_user_has_no_valid_anchor')
 if usable==0 or neartied/max(usable,1)>=.99:reasons.append('Audio_rank_almost_all_tied')
 if overlap['B2-B3']>=.95:reasons.append('B3_B2_top8_overlap_atleast.95')
 if overlap['B3-B4']>=.95:reasons.append('B3_B4_top8_overlap_atleast.95')
 if b3['active']==0:reasons.append('B3_no_active_hinge_on_frozen_B0')
 passed=not reasons;np.savez_compressed(PRIVATE/f'selections_development_{seed}_private.npz',**output)
 summaries=[]
 for arm,c in counters.items():
  total=max(c['count'],1);same=c['sameword'];cross=c['count']-same
  summaries.append(dict(arm=arm,count=c['count'],sameword_fraction=same/total,crossword_fraction=cross/total,mean_reference_ACC_cosine=c['reference_sum']/total,
   mean_ranking_cosine=c['rank_sum']/total,reference_hinge_active_fraction=c['active']/total,reference_hinge_mean=c['hinge_sum']/total,
   sameword_mean_reference_ACC_cosine=c['same_reference_sum']/same if same else None,crossword_mean_reference_ACC_cosine=c['cross_reference_sum']/cross if cross else None,
   sameword_hinge_fraction=c['same_active']/same if same else None,crossword_hinge_fraction=c['cross_active']/cross if cross else None,
   negative_user_counts=c['users'].tolist(),negative_word_counts={str(word):int(c['words'][word]) for word in OPT}))
 hardhash=hashlib.sha256(output['hard16'].tobytes()+output['hard16_keep'].tobytes()).hexdigest()
 report=dict(status='PASS' if passed else 'STOP',seed=seed,training_windows=621,batches_audited=1000,summary=summaries,top8_overlap=overlap,
  intra_sameuser_sameword_permutation_Top8_overlap=intra_overlap[0]/max(intra_overlap[1],1),within_fixed_identity_word_repeatability=repeated,
  per_user_anchors=[dict(user=i+1,valid_anchors=int(anchors_user[i]),B3_selected=int(b3_count_user[i]),B3_active_hinge=int(b3_active_user[i])) for i in range(10)],
  usable_anchors=usable,near_tied_fraction=neartied/max(usable,1),incomplete_Top16_fraction=short16/max(usable,1),incomplete_Top8_fraction=short8/max(usable,1),
  shared_hard16_sha256=hardhash,reference_checkpoint_sha256=sha(basepath),reference_model_state_sha256=before,
  selected_index_sha256={arm:hashlib.sha256(output[arm+'_negative'].tobytes()+output[arm+'_keep'].tobytes()).hexdigest() for arm in ['B1','B2','B3','B4']},
  stop_reasons=reasons,query_Audio_reads=0,developer_ACC_scores_used_for_gate=0,
  interpretation='selection variation/repeatability is not identity benefit;cannot separate pronunciation detail from recording noise without independent recordings')
 (OUT/f'candidate_audit_seed{seed}_public.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 gate=dict(passed=passed,seed=seed,stop_reasons=reasons,reference_checkpoint_sha256=sha(basepath),shared_hard16_sha256=hardhash,
  private_selection_cache_sha256=sha(PRIVATE/f'selections_development_{seed}_private.npz'),protocol_sha256=digest(spec),audited_all1000_training_batches=True)
 (OUT/f'candidate_gate_seed{seed}_public.json').write_text(json.dumps(gate,indent=2),encoding='utf-8');print('V2_CANDIDATE_GATE',passed,reasons,overlap,'B3hinge',b3['active']/max(b3['count'],1),flush=True)

if __name__=='__main__':
 torch.set_num_threads(4)
 with threadpool_limits(limits=4):run()
