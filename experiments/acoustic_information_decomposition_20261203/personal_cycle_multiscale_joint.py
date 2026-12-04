"""Compare personalized CycleGAN and multiscale Audio TDNN with identical K8 trials."""
import argparse
import copy
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import cycle_matched_cpu as cycle
import run as study
from context import CACHE, DEV, FOLDS, SOURCE
from matched_k12_coverage import EN, ZH, write_json
from operating_targets import threshold, training_spaces
from refine_p3_channels import space
from verify import independent_metrics

ev=study.ev
OUT=cycle.OUT.parent/'vr_personal_cycle_multiscale_joint'


def finetune(g,f,x,y,seed):
    g,f=copy.deepcopy(g),copy.deepcopy(f)
    params=list(g.parameters())+list(f.parameters())
    opt=torch.optim.Adam(params,lr=2e-5,betas=(.5,.999))
    rng=np.random.default_rng(seed)
    for _ in range(25):
        j=rng.choice(len(x),min(4,len(x)),replace=False)
        a,b=x[j],y[j]
        ga,fb=g(a),f(b)
        paired=F.l1_loss(ga,b)+F.l1_loss(fb,a)
        cycle_loss=F.l1_loss(f(ga),a)+F.l1_loss(g(fb),b)
        opt.zero_grad()
        (10*paired+10*cycle_loss).backward()
        torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
        opt.step()
    return g,f


def dual_column(z,reg,anchor):
    means=z[reg].mean(1)
    directions=ev.unit(means)
    partitions=np.array([[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]])
    quality=[directions[a]@directions[b]+directions[c]@directions[d]
             for (a,b),(c,d) in partitions]
    centers=means[partitions[np.argmax(quality)]].mean(1)
    prototypes=ev.unit(ev.unit(centers)+anchor)
    return (z@prototypes.T).max(1)


def run(_out,private,models,tasks,users,words,_roles,_prov,evaluation,_confirmed):
    OUT.mkdir(parents=True,exist_ok=True)
    study.args=SimpleNamespace(architecture='multiscale')
    with np.load(SOURCE/'acc_private.npz') as d,np.load(CACHE/'reference_embeddings_private.npz') as r:
        idx,refs=r['indices'],r['embeddings']
        raw,valid=d['acc'],d['valid']
        fit_u,fit_w=d['user'][idx],d['word'][idx]
        ordinal=d['ordinal'][evaluation]
        reg=np.array([[[np.flatnonzero((users==u)&(words==w)&(ordinal==j))[0]
                        for j in (0,1)] for w in study.GALLERY] for u in ev.USERS])
        register=evaluation[reg.ravel()]
        assert not np.isin(idx,evaluation).any() and len(np.unique(register))==80
        fit_audio,fit_mask=cycle.audio_targets(d,idx)
        register_audio,register_mask=cycle.audio_targets(d,register,
            OUT/f'registration_audio_seedset{args.seeds[0]}_private.npz')
    assert len(register_mask)==80
    valid_counts=register_mask.reshape(10,8).sum(1)
    assert min(valid_counts)>=4
    x=F.interpolate(torch.from_numpy(np.concatenate([raw[idx],raw[evaluation]]).reshape(-1,3,49,146)[:,:,:,4:-4]),
                    size=(40,32),mode='bilinear',align_corners=True)
    y=F.interpolate(torch.from_numpy(np.concatenate([fit_audio,register_audio])),
                    size=(40,32),mode='bilinear',align_corners=True)
    _,_,cal,query=tasks[-1]
    query=query[~np.isin(words[query],EN+ZH)]
    assert len(query)==647 and len(cal)==233
    trials=[('history',None,cal,query)]
    for w in DEV:
        trials.append(('dev',int(w),np.flatnonzero(np.isin(words,[o for o in DEV if o!=w])),
                       np.flatnonzero(words==w)))
    assert all(not np.isin(reg,np.r_[c,q]).any() for _,_,c,q in trials)
    for seed in args.seeds:
        result=OUT/f'seed{seed}_public.json'
        if result.is_file():
            continue
        audio_spaces={}
        base_spaces=training_spaces(private,'ACC',{k:v for k,v in models['ACC'].items() if k[1]==seed})
        owners={a:[] for a in ('personal_cycle','joint')}
        for fold,held in enumerate(FOLDS):
            held_rows=np.isin(fit_w,held)
            legal=np.flatnonzero(~held_rows&fit_mask)
            def norm(z):
                train=z[legal]
                return ((z-train.mean((0,2,3),keepdim=True))/(3*train.std((0,2,3),keepdim=True).clamp_min(1e-6))).clamp(-1,1)
            a,b=norm(x),norm(y)
            acc_query=models['ACC'][fold,seed]
            ref_hold=refs[fold][held_rows]
            state=torch.load(cycle.OUT/f's{seed}_f{fold}_w10_n200_private.pt',weights_only=True)
            g,f=cycle.Generator(3,1),cycle.Generator(1,3)
            g.load_state_dict(state['G'])
            f.load_state_dict(state['F'])
            multiscale_cache=OUT/f'tdnn_s{seed}_f{fold}_private.pt'
            with np.load(CACHE/f'normalization_fold{fold}_private.npz') as z:
                mean,std=z['mean'][None,:,None],z['std'][None,:,None]
            fit_x=torch.tensor((raw[idx]-mean)/std)
            fit_valid=torch.tensor(valid[idx])
            if multiscale_cache.is_file():
                tdnn=study.model_for('multiscale')
                tdnn.load_state_dict(torch.load(multiscale_cache,weights_only=True))
            else:
                with np.load(private/f'seed{seed}'/f'targets_fold{fold}_private.npz') as target:
                    assert np.array_equal(target['indices'],idx)
                    labels=torch.tensor(fit_u,dtype=torch.long)
                    tdnn,_=study.train(seed,fold,'D0',fit_x,fit_valid,target['batches'],
                       labels,torch.tensor(fit_w),torch.tensor(target['target']),torch.tensor(target['mask']))
                torch.save(tdnn.state_dict(),multiscale_cache)
            audio_fit=ev.unit(ev.forward(tdnn,fit_x[held_rows],fit_valid[held_rows]))
            audio_query=ev.unit(ev.forward(tdnn,torch.tensor((raw[evaluation]-mean)/std),torch.tensor(valid[evaluation])))
            def concat(cycle_part,audio_part,ref):
                if cycle_part is None:
                    return ev.unit(np.column_stack((ref,.5*audio_part)))
                if audio_part is None:
                    return ev.unit(np.column_stack((ref,.5*cycle_part)))
                scale=.5/np.sqrt(2)
                return ev.unit(np.column_stack((ref,scale*cycle_part,scale*audio_part)))
            audio_spaces[fold]=space(concat(None,audio_fit,ref_hold),concat(None,audio_query,acc_query),
                                     fit_u[held_rows],fit_w[held_rows])
            shared=cycle.embeddings(g,f,a[:len(idx)][held_rows],False)[0]
            loc,scale=shared.mean(0),shared.std(0).clip(1e-6)
            shared=ev.unit((shared-loc)/scale)
            columns={arm:[] for arm in owners}
            for j,uid in enumerate(ev.USERS):
                good=np.flatnonzero(register_mask[8*j:8*(j+1)])+8*j
                gg,_=finetune(g,f,a[len(idx)+reg.ravel()[good]],b[len(idx)+good],[seed,fold,int(uid)])
                emb=cycle.embeddings(gg,f,a[len(idx):],False)[0]
                personal=ev.unit((emb-loc)/scale)
                for arm in owners:
                    shared_train=concat(shared,audio_fit if arm=='joint' else None,ref_hold)
                    own_test=concat(personal,audio_query if arm=='joint' else None,acc_query)
                    _,z,_,anchor=space(shared_train,own_test,fit_u[held_rows],fit_w[held_rows])
                    columns[arm].append(dual_column(z,reg[j],anchor[j]))
            for arm,values in columns.items():
                owners[arm].append(np.column_stack(values))
            print('completed',seed,fold,'multiscale and ten personal generators',flush=True)
        scorers={'ACC':study.cost_scorer(base_spaces,reg),'multiscale_audio':study.cost_scorer(audio_spaces,reg)}
        for arm,parts in owners.items():
            scores=ev.margin(np.mean(parts,axis=0))
            scorers[arm]=lambda index,scores=scores:scores[index]
        rows=[]
        for arm,score in scorers.items():
            for stage,word,c,q in trials:
                cutoff=threshold(score(c),users[c],'far5')
                scores=score(q)
                for j,uid in enumerate(ev.USERS):
                    rows.append(dict(arm=arm,seed=seed,word=word,stage=stage,user=int(uid),
                        **independent_metrics(users[q]==uid,scores[:,j],cutoff)))
        save=result.with_suffix('.tmp')
        write_json(save,dict(seed=seed,rows=rows,valid_registration_pairs=valid_counts.tolist(),
                             k8_history_queries=len(query),personal_steps=25))
        save.replace(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',choices=ev.SEEDS,default=ev.SEEDS)
    p.add_argument('--threads',type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        ev.run(coverage_confirmation=True,coverage_runner=run)
