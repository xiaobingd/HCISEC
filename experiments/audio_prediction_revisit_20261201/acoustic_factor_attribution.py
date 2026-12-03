"""Factorial target interventions on matched 39-output acoustic readouts."""
import itertools
import math
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import evaluate_word_transfer as ev
from context import ROOT, SOURCE, CACHE, DEV, FOLDS
from objective import Predictor
from matched_k12_coverage import make_scorer, GALLERIES, EN, ZH, write_json
from operating_targets import threshold, aggregate
from refine_p3_channels import space
from verify import independent_metrics

OUT=ROOT/'outputs/vr261203_acoustic_factor_attribution'
NAMES=['logF0_distribution','periodicity_strength','voiced_fraction','relative_spectrum_median','relative_spectrum_IQR']
GROUP=np.repeat(np.arange(5),[4,2,1,16,16])
FIELDS=('FAR','FRR','HTER','EER','AUC')
GAIN=np.array([-1,-1,-1,-1,1])


def group_credit(scores):
    result=[]
    for g in range(5):
        bit=1<<g
        effect=np.zeros_like(scores[0])
        for mask in range(32):
            if mask&bit:continue
            k=mask.bit_count()
            effect+=(scores[mask|bit]-scores[mask])/(5*math.comb(4,k))
        result.append(effect*GAIN)
    assert np.allclose(sum(result),(scores[31]-scores[0])*GAIN)
    return np.stack(result)


def experiment(out,private,models,tasks,u,w,roles,prov,ii,confirmed):
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'protocol_public.json',dict(groups=NAMES,dimensions=[4,2,1,16,16],primary='HTER Shapley, lower-is-better metrics flipped to express benefit; all 32 subsets. Different-user same-word training donors vs true. Native and independent readout anchors compared separately.',
        confirmation='candidate requires positive macro HTER contribution in both word pools and both frozen-backbone contexts, then check users, seeds, leave-one-out and net gain vs pure ACC. Correlated groups share interaction credits; this is conditional readout attribution.',
        readout='same 64 pretrained hidden activations; all 39 output coordinates fitted with identical centered, standardized ridge penalty 1 in sample-sum units. One joint real and one mismatched regression per fold/seed. Mixing columns exactly equals refitting that hybrid target because squared loss is separable. Matched cases use identical training rows, weights and no target selection.',
        protocol='K12 fixed 4-word gallery, 10 known people, U05 excluded only from target macro. Calibration Q95 pooled with all people. 4 development words/197 windows and 11 historical words/647 windows already examined. 3 acoustic seeds. No query Audio.'))
    with np.load(SOURCE/'acc_private.npz') as data,np.load(CACHE/'reference_embeddings_private.npz') as ref:
        idx=ref['indices'];rv=ref['embeddings'];acc=data['acc'];vm=data['valid'];users=data['user'];words=data['word'];order=data['ordinal'][ii]
    assert not np.isin(ii,idx).any()
    def first(user,v):
        hit=np.flatnonzero((u==user)&(w==v))
        return hit[np.argsort(order[hit])[:3]]
    reg=np.array([[i for v in GALLERIES['both_alt_zh'] for i in first(uid,v)] for uid in ev.USERS])
    assert reg.shape==(10,12) and np.unique(reg).size==120
    _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],EN+ZH)]
    splits=[('dev',v,np.flatnonzero(np.isin(w,[a for a in DEV if a!=v])),np.flatnonzero(w==v)) for v in DEV]+[('history',-1,cal,q)]
    assert all(not set(w[c])&set(w[t]) and not set(w[reg].ravel())&set(w[np.r_[c,t]]) for _,_,c,t in splits)
    scores=[];credits=[];ablation=[]
    for encoder in ('P3','P4'):
        for seed in ev.SEEDS:
            cache=[]
            for f,held in enumerate(FOLDS):
                with np.load(private/f'seed{seed}'/f'targets_fold{f}_private.npz') as targets:
                    assert np.array_equal(idx,targets['indices'])
                    fit=targets['mask'].astype(bool)
                    donor=targets['P4_donor'][fit]
                    assert np.all(users[idx][fit]!=users[idx][donor]) and np.array_equal(words[idx][fit],words[idx][donor])
                    assert not np.isin(words[idx][fit],held).any()
                    y=np.concatenate([targets['target'][fit],targets['target'][donor]],axis=1).astype(float)
                held_ix=np.flatnonzero(np.isin(words[idx],held))
                sel=np.r_[idx[fit],idx[held_ix],ii]
                with np.load(CACHE/f'normalization_fold{f}_private.npz') as nr:
                    x=torch.tensor((acc[sel]-nr['mean'][None,:,None])/nr['std'][None,:,None])
                model=Predictor(encoder)
                model.load_state_dict(torch.load(private/f'seed{seed}'/f'predictor_fold{f}_{encoder}_private.pt',weights_only=True)['model'])
                model.head=model.head[:-1]
                h=ev.forward(model,x,torch.tensor(vm[sel]))
                n=fit.sum();center=h[:n].mean(0);h=(h-center)/np.maximum(h[:n].std(0),1e-5)
                # A final centering absorbs numerical deviations from mean zero.
                h-=h[:n].mean(0)
                bias=y.mean(0)
                coef=np.linalg.solve(h[:n].T@h[:n]+np.eye(h.shape[1]),h[:n].T@(y-bias))
                pred=h[n:]@coef+bias
                cache.append((pred[:,:39],pred[:,39:],held_ix,rv[f][held_ix],models['ACC'][f,seed]))
            block={}
            for mask in range(32):
                channels=(mask&(1<<GROUP))!=0
                sp={}
                for f,(true,wrong,h,tr,te) in enumerate(cache):
                    pred=ev.unit(np.where(channels,true,wrong))
                    fused_tr=ev.unit(np.concatenate([tr,.5*pred[:len(tr)]],axis=1))
                    fused_te=ev.unit(np.concatenate([te,.5*pred[len(tr):]],axis=1))
                    sp[f]=space(fused_tr,fused_te,users[idx][h],words[idx][h])
                score=make_scorer(sp,{f:{} for f in sp},reg,'dual')
                all_scores=score(np.arange(len(u)))
                for stage,word,c,t in splits:
                    cutoff=threshold(all_scores[c],u[c],'far5')
                    vals=[]
                    for j,uid in enumerate(ev.USERS):
                        if uid==5:continue
                        m=independent_metrics(u[t]==uid,all_scores[t,j],cutoff)
                        vals.append([m[k] for k in FIELDS])
                    block.setdefault((stage,int(word)),[]).append(np.array(vals))
            for (stage,word),values in block.items():
                arr=np.stack(values)
                credit=group_credit(arr)
                for mask in range(32):
                    scores.append(dict(encoder=encoder,seed=seed,stage=stage,word=word,mask=mask,
                                       **dict(zip(FIELDS,arr[mask].mean(0)))))
                for g,name in enumerate(NAMES):
                    for i,uid in enumerate(ev.USERS[ev.USERS!=5]):
                        common=dict(encoder=encoder,seed=seed,stage=stage,word=word,group=name,user=int(uid))
                        credits.append(dict(**common,**dict(zip(FIELDS,credit[g,i]))))
                        ablation.append(dict(**common,**dict(zip(FIELDS,(arr[31,i]-arr[31^(1<<g),i])*GAIN))))
            print('completed',encoder,seed,flush=True)
    write_json(OUT/'results_public.json',dict(scores=scores,shapley=credits,full_minus_leave_one_out=ablation))


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        ev.run(coverage_confirmation=True,coverage_runner=experiment)
