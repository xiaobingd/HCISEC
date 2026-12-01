"""Frozen acoustic predictors and matched score ensembles on disjoint words."""
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_curve

from context import CACHE, DEV, FOLDS, IdentityEncoder, OPT, ROOT, SOURCE, base, sha
from objective import Predictor
from evaluate import metrics
from verify import independent_metrics
from statistics import paired

OUT = ROOT/'outputs/vr261201_audio_prediction_revisit/word_transfer'
PRIVATE = ROOT/'outputs/vr261119_10x40_raw_acc/prediction_revisit_20261201'
ARMS = ['ACC', 'P3', 'P4', 'P5']
SEEDS = [42, 43, 44]
USERS = np.arange(1, 11)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def cos(x, p):
    return np.einsum('nd,ud->nu', x, p, optimize=False)


def margin(s):
    return s-np.stack([np.delete(s,i,axis=1).max(1) for i in range(10)],axis=1)


def forward(model, x, valid):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(x[sl],valid[sl]).numpy() for sl in np.array_split(np.arange(len(x)), max(1,(len(x)+39)//40))]).astype(float)


def run(efficiency=False, backend=False, fusion=False, trial_backend=False, rank_adapter=False, rank_calibration=False, operating_targets=False, coverage=False, coverage_confirmation=False, coverage_runner=None):
    global OUT
    if efficiency:
        OUT = OUT/'efficiency_and_roc'
    if backend:
        OUT=OUT/'backend_3member'
    if fusion:
        OUT=OUT/'fusion_3member'
    if trial_backend:
        OUT=OUT/'set_backend_3member'
    if rank_adapter:
        OUT=OUT/'rank_adapter_3member'
    if rank_calibration:
        OUT=OUT/'rank_calibration_3member'
        rank_adapter=True
    if operating_targets:
        OUT=OUT/'operating_targets_3member'
    if coverage:
        OUT=OUT/'matched_k12_coverage'
    if coverage_confirmation:
        OUT=OUT/'matched_k12_confirmation'
    OUT.mkdir(parents=True, exist_ok=True)
    roles = dict(short=base.SHORT, long=base.LONG, chinese=base.CHINESE)
    protocol = dict(fit_words=OPT, reference_folds=FOLDS, evaluation_dev_words=DEV,
                    registration_words=base.REG, calibration_words=base.CAL, formal_query_words=roles,
                    primary='all ten identities; formal English pooled macro EER and actual FAR/FRR at 5% calibration target',
                    primary_control='matched ACC ensemble from same three reference spaces, same registration',
                    methods=ARMS, seeds=SEEDS, fusion_gamma=.5,
                    score_rule='average cosine scores across frozen models then recompute competitor margin; equal weights',
                    single_model='report all nine members and aggregate, no member selection',
                    registration='DEV K6 first three windows per two words; formal fixed original K12 indices',
                    threshold='calibration pooled impostor Q95 higher, nextafter; per task/arm/scoring mode',
                    evaluation_audio=False, historical_word_pool=True,
                    development_not_used_to_select_formal_method=True)
    if efficiency:
        protocol.update(followup='fixed seed42 three-member ensemble; retrospective query ROC at matched 5% FAR, descriptive only', small_ensemble_seed=42)
    if backend or fusion:
        from optimize_three_member_backend import rules
        protocol.update(seeds=[42], single_model='fixed three-member ensemble only', backend_search=rules(fusion),
                        development_not_used_to_select_formal_method=False)
    if trial_backend or rank_adapter:
        from trial_set_backend import settings
        protocol.update(seeds=[42], single_model='fixed three-member ensemble only', trial_backend=settings(rank_adapter,rank_calibration),
                        development_not_used_to_select_formal_method=False)
    if operating_targets:
        from operating_targets import design
        protocol.update(seeds=[42], single_model='fixed three-member ensemble', operating_target_study=design(),
                        development_not_used_to_select_formal_method=False, threshold='two prespecified calibration policies; see operating_target_study')
    file = OUT/'protocol_public.json'
    if coverage or coverage_confirmation:
        from matched_k12_coverage import design
        protocol=design()
    if coverage_confirmation:
        from coverage_confirmation import confirmation_design
        protocol=confirmation_design(OUT.parent/'matched_k12_coverage')
    if file.exists(): assert json.loads(file.read_text()) == protocol
    else: file.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    data = np.load(SOURCE/'acc_private.npz'); users, words = data['user'], data['word']
    eval_words = DEV + base.REG + base.CAL + sum(roles.values(), [])
    assert len(set(eval_words)) == len(eval_words) and not set(eval_words)&set(OPT)
    ii = np.flatnonzero(np.isin(words,eval_words)); u,w = users[ii],words[ii]
    acc = data['acc'][ii]; valid=torch.tensor(data['valid'][ii]); cache_index=np.full(len(users),-1);cache_index[ii]=np.arange(len(ii))
    tasks=[]
    for j, word in enumerate(DEV):
        enrollment_words = [DEV[(j+2)%4],DEV[(j+3)%4]]
        reg=np.array([[k for rw in enrollment_words for k in np.flatnonzero((u==uid)&(w==rw))[:3]] for uid in USERS]);assert reg.shape==(10,6)
        tasks.append((f'dev{j}',reg,np.flatnonzero(w==DEV[(j+1)%4]),np.flatnonzero(w==word)))
    reg=cache_index[data['registration_indices']];cal=np.flatnonzero(np.isin(w,base.CAL));q=np.flatnonzero(np.isin(w,sum(roles.values(),[])))
    assert reg.shape==(10,12) and np.all(reg>=0) and len(q)==913 and len(cal)==233
    tasks.append(('formal',reg,cal,q))
    assert sum(len(t[3]) for t in tasks[:-1])==197
    for _,reg,cal,q in tasks:
        assert np.all(u[reg]==USERS[:,None]) and len(np.unique(reg))==reg.size
        assert not np.isin(reg,np.r_[cal,q]).any() and not np.isin(cal,q).any()
    models={arm:{} for arm in ARMS}; provenance=[]
    original=ROOT/'outputs/vr261201_audio_prediction_revisit'
    for fold,held in enumerate(FOLDS):
        ref_path=CACHE/f'reference_fold{fold}_private.pt';normalization=CACHE/f'normalization_fold{fold}_private.npz';norm=np.load(normalization)
        train=np.flatnonzero(np.isin(words,[a for a in OPT if a not in held]));assert np.array_equal(train,norm['fit_indices'])
        x=torch.tensor((acc-norm['mean'][None,:,None])/norm['std'][None,:,None]);state=torch.load(ref_path,weights_only=True)
        assert state['fit_words']==[v for v in OPT if v not in held] and state['seed']==42 and state['steps']==1000
        encoder=IdentityEncoder(8);encoder.load_state_dict(state['model']);e=forward(encoder,x,valid)
        for seed in ([42] if backend or fusion or trial_backend or rank_adapter or operating_targets or coverage else SEEDS):
            models['ACC'][fold,seed]=e
            for arm in ARMS[1:]:
                path=PRIVATE/f'seed{seed}'/f'predictor_fold{fold}_{arm}_private.pt';trainmeta=json.loads((original/f'seed{seed}'/f'predictor_fold{fold}_{arm}_training_public.json').read_text());state=torch.load(path,weights_only=True)
                assert state['seed']==seed and state['fold']==fold and state['steps']==500 and sha(path)==trainmeta['checkpoint_sha256']
                target=PRIVATE/f'seed{seed}'/f'targets_fold{fold}_private.npz';assert sha(target)==trainmeta['target_cache_sha256'] and np.array_equal(np.load(target)['train_indices'],train)
                predictor=Predictor(arm);predictor.load_state_dict(state['model']);prediction=forward(predictor,x,valid)
                models[arm][fold,seed]=unit(np.concatenate([e,.5*unit(prediction)],1))
                provenance.append(dict(arm=arm,fold=fold,seed=seed,predictor_sha256=sha(path),reference_sha256=sha(ref_path),normalization_sha256=sha(normalization),target_cache_sha256=sha(target)))
        print('EMBEDDED_FOLD',fold,flush=True)
    if coverage or coverage_confirmation:
        from matched_k12_coverage import run_coverage
        runner=coverage_runner or run_coverage
        runner(OUT,PRIVATE,models,tasks,u,w,roles,provenance,ii,coverage_confirmation)
        return
    if operating_targets:
        from operating_targets import run_study
        run_study(OUT,PRIVATE,models,tasks,u,w,roles,provenance)
        return
    if backend or fusion:
        from optimize_three_member_backend import evaluate_backend
        evaluate_backend(OUT,PRIVATE,models,tasks,u,w,roles,provenance,fusion_only=fusion)
        return
    if trial_backend or rank_adapter:
        from trial_set_backend import run_trial
        run_trial(OUT,PRIVATE,models,tasks,u,w,roles,provenance,rank_adapter=rank_adapter,rank_calibration=rank_calibration)
        return
    locked={}; plans=[]
    for task,reg,cal,q in tasks:
        for arm, members in models.items():
            prototypes={member:unit(z[reg].mean(1)) for member,z in members.items()}
            components={f'f{fold}s{seed}':[(z,prototypes[fold,seed])] for (fold,seed),z in members.items()}
            components['ensemble']=list(zip(members.values(),prototypes.values()))
            if efficiency:
                components['three_members']=[(members[fold,42],prototypes[fold,42]) for fold in range(3)]
            for member, pieces in components.items():
                scores=margin(np.mean([cos(z[cal],p) for z,p in pieces],axis=0))
                negatives=scores[u[cal,None]!=USERS]; threshold=float(np.nextafter(np.quantile(negatives,.95,method='higher'),np.inf))
                key=f'{task}_{arm}_{member}';locked[key]=threshold;plans.append((task,arm,member,pieces,q,threshold))
    private=PRIVATE/('word_transfer_efficiency_thresholds_private.npz' if efficiency else 'word_transfer_thresholds_private.npz')
    np.savez_compressed(private,**locked)
    (OUT/'threshold_lock_public.json').write_text(json.dumps(dict(count=len(locked), sha256=sha(private), calibration_FAR_target=.05, query_scores_before_lock=0),indent=2),encoding='utf-8')
    rows=[]; error=0.; per_word=[]
    for task,arm,member,pieces,q,tau in plans:
        value=margin(np.mean([cos(z[q],p) for z,p in pieces],axis=0))
        masks={'dev':np.ones(len(q),bool)} if task!='formal' else {'formal_all':np.ones(len(q),bool),'formal_english':np.isin(w[q],roles['short']+roles['long']),**{k:np.isin(w[q],r) for k,r in roles.items()}}
        for section,keep in masks.items():
            for uid in USERS:
                y=u[q[keep]]==uid; s=value[keep,uid-1]; measured=metrics(y,s,tau);replay=independent_metrics(y,s,tau)
                error=max(error,*(abs(measured[k]-replay[k]) for k in replay))
                rows.append(dict(task=task,arm=arm,member=member,section=section,user=int(uid),**measured))
                if efficiency:
                    fpr,tpr,_=roc_curve(y,s,drop_intermediate=False)
                    rows[-1]['query_ROC_FRR_at_FAR5']=float(1-tpr[fpr<=.05].max())
        if member=='ensemble':
            for word in np.unique(w[q]):
                mask=w[q]==word
                for uid in USERS:
                    per_word.append(dict(task=task,arm=arm,word=int(word),user=int(uid),**metrics(u[q[mask]]==uid,value[mask,uid-1],tau)))
    assert error<1e-10
    keys=['EER','HTER','FAR','FRR','AUC'];summary=[];comparisons=[]
    if efficiency:
        keys.append('query_ROC_FRR_at_FAR5')
    sections=['dev','formal_all','formal_english','short','long','chinese']
    for section in sections:
        subset=[row for row in rows if row['section']==section]
        for arm in ARMS:
            for mode in ['ensemble','individual_mean']+(['three_members'] if efficiency else []):
                group=[r for r in subset if r['arm']==arm and (r['member']==mode if mode!='individual_mean' else r['member'].startswith('f'))]
                summary.append(dict(section=section,arm=arm,mode=mode,**{k:float(np.mean([r[k] for r in group])) for k in keys}))
        comparisons.extend(dict(section=section,**r) for r in paired([r for r in subset if r['member']=='ensemble'],'arm','P3',['ACC','P4','P5'],keys))
    result=dict(summary=summary,comparisons=comparisons,ensemble_per_user_word=per_word,
                per_user_and_model=rows,provenance=provenance,independent_metric_max_error=error)
    (OUT/'results_public.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print(json.dumps([r for r in summary if r['section'] in ['dev','formal_english','formal_all']],indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--efficiency',action='store_true')
    mode.add_argument('--optimize-backend',action='store_true')
    mode.add_argument('--optimize-fusion',action='store_true')
    mode.add_argument('--trial-backend',action='store_true')
    mode.add_argument('--rank-adapter',action='store_true')
    mode.add_argument('--rank-calibration',action='store_true')
    mode.add_argument('--operating-targets',action='store_true')
    mode.add_argument('--matched-k12-coverage',action='store_true')
    mode.add_argument('--coverage-confirmation',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4): run(args.efficiency,args.optimize_backend,args.optimize_fusion,args.trial_backend,args.rank_adapter,args.rank_calibration,args.operating_targets,args.matched_k12_coverage,args.coverage_confirmation)
