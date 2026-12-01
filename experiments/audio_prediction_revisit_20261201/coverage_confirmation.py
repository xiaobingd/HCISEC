"""Frozen-gallery replication and one development-gated genuine-tail calibration."""
import json

import numpy as np

from context import sha
from evaluate_word_transfer import ARMS, SEEDS, USERS
from matched_k12_coverage import make_scorer, training_pairs, write_json
from operating_targets import FIELDS, aggregate, threshold, training_spaces
from statistics import paired
from verify import independent_metrics


def confirmation_design(prior):
    return dict(
        source_protocol=sha(prior/'protocol_public.json'),
        locked_selection=sha(prior/'selection_public.json'),
        replication='repeat the selected gallery/scorer and the previous single/original comparator for acoustic predictor seeds 42,43,44; ACC backbone, splits, enrollment windows and query windows identical; no across-seed score averaging',
        extra_calibration='one candidate only, applied to all users; offset=min(0,genuine cal Q10 minus pooled impostor cutoff) times 0.5*n/(n+12), capped at -0.15; recompute pooled impostor Q95 on adjusted calibration scores',
        gate='development only; averaged across seeds and rotations: actual macro FAR <= 5% and <= global, strictly smaller FRR and worst-two mean FRR, no loss of number of users below 10% and worst individual FAR <= max(global worst,10%). If failed do not score candidate on historical queries',
        inference='single ACC query; known identities; 647 historical queries, previously evaluated; three acoustic initializations share the same identity backbone')


def calibration(scores, users, personal):
    cut=threshold(scores,users,'far5')
    shift=np.zeros(len(USERS))
    if personal:
        for j,uid in enumerate(USERS):
            genuine=scores[users==uid,j]
            deficit=min(0.,float(np.quantile(genuine,.10))-cut)
            shift[j]=max(-.15,.5*len(genuine)/(len(genuine)+12)*deficit)
        cut=threshold(scores-shift,users,'far5')
    assert ((scores-shift)[users[:,None]!=USERS]>=cut).mean()<=.05
    return shift,cut


def tail_summary(rows):
    persons=[aggregate([r for r in rows if r['user']==uid]) for uid in USERS]
    return dict(**aggregate(persons), worst_two_FRR=float(np.mean(sorted(r['FRR'] for r in persons)[-2:])),
                max_user_FAR=max(r['FAR'] for r in persons),users_under_10=sum(r['FRR']<.10 for r in persons))


def run_confirmation(out,private,models,reg,development,historical,users,provenance):
    prior=out.parent/'matched_k12_coverage'
    selection=json.loads((prior/'selection_public.json').read_text())
    method,gallery=selection['method'],selection['gallery']
    scorers={}
    for seed in SEEDS:
        for arm in ARMS:
            folds={(f,s):z for (f,s),z in models[arm].items() if s==seed}
            assert len(folds)==3
            spaces,means=training_spaces(private,arm,folds,with_word_centers=True)
            edges={fold:training_pairs(m) for fold,m in means.items()}
            scorers[seed,arm,'chosen']=make_scorer(spaces,edges,reg[gallery],method)
            if arm=='P3':
                scorers[seed,arm,'previous']=make_scorer(spaces,edges,reg['original'],'single')

    def evaluate(stages,configs,name):
        plans=[];locks={}
        for seed in SEEDS:
            for arm,variant,policy in configs:
                scorer=scorers[seed,arm,variant]
                for task,cal,q in stages:
                    offset,cut=calibration(scorer(cal),users[cal],policy=='personal')
                    locks[f'{task}_{seed}_{arm}_{variant}_{policy}']=np.r_[offset,cut]
                    plans.append((seed,arm,variant,policy,task,q,scorer,offset,cut))
        path=private/f'coverage_confirmation_{name}_private.npz'
        np.savez_compressed(path,**locks)
        write_json(out/f'{name}_lock_public.json',dict(count=len(locks),sha256=sha(path)))
        rows=[]
        for seed,arm,variant,policy,task,q,scorer,offset,cut in plans:
            s=scorer(q)-offset
            for j,uid in enumerate(USERS):
                rows.append(dict(seed=seed,arm=arm,variant=variant,policy=policy,user=int(uid),task=task,
                                 **independent_metrics(users[q]==uid,s[:,j],cut)))
        return rows

    dev=evaluate(development,[('P3','chosen',p) for p in ('global','personal')],'dev')
    dev_summary={p:tail_summary([r for r in dev if r['policy']==p]) for p in ('global','personal')}
    old,new=dev_summary['global'],dev_summary['personal']
    checks=dict(far_at_most_5=new['FAR']<=.05,far_not_higher=new['FAR']<=old['FAR'],frr_lower=new['FRR']<old['FRR'],
                tail_lower=new['worst_two_FRR']<old['worst_two_FRR'],user_coverage=new['users_under_10']>=old['users_under_10'],
                personal_far_bound=new['max_user_FAR']<=max(old['max_user_FAR'],.10))
    promoted=all(checks.values())
    write_json(out/'development_gate_public.json',dict(summary=dev_summary,checks=checks,promoted=promoted))
    configs=[('P3','previous','global')]+[(arm,'chosen','global') for arm in ARMS]
    if promoted:
        configs += [(arm,'chosen','personal') for arm in ARMS]
    formal=evaluate(historical,configs,'historical')
    reports=[];user_means=[];by_seed=[]
    for arm,variant,policy in configs:
        group=[r for r in formal if (r['arm'],r['variant'],r['policy'])==(arm,variant,policy)]
        reports.append(dict(arm=arm,variant=variant,policy=policy,**tail_summary(group)))
        for uid in USERS:
            user_means.append(dict(arm=arm,variant=variant,policy=policy,user=int(uid),
                                   **aggregate([r for r in group if r['user']==uid])))
        for seed in SEEDS:
            by_seed.append(dict(arm=arm,variant=variant,policy=policy,seed=seed,**tail_summary([r for r in group if r['seed']==seed])))
    prev=json.loads((prior/'results_public.json').read_text())
    for arm,variant,policy in configs:
        if policy!='global':
            continue
        reference=next(r for r in prev['summary'] if r['stage']=='formal' and r['section']=='all' and r['arm']==arm
                       and (r['method'],r['gallery'])==((method,gallery) if variant=='chosen' else ('single','original')))
        replay=next(r for r in by_seed if (r['arm'],r['variant'],r['policy'],r['seed'])==(arm,variant,policy,42))
        assert max(abs(reference[k]-replay[k]) for k in FIELDS)<1e-12
    for k in FIELDS:
        acc=[r[k] for r in by_seed if r['arm']=='ACC' and r['policy']=='global']
        assert np.ptp(acc)<1e-12
    comparison=paired([r for r in formal if r['arm']=='P3' and r['policy']=='global'],'variant','chosen',['previous'],FIELDS)
    control=paired([r for r in formal if r['variant']=='chosen' and r['policy']=='global'],'arm','P3',['ACC','P4','P5'],FIELDS)
    write_json(out/'results_public.json',dict(locked_gallery=gallery,locked_scorer=method,development=dev_summary,
               calibration_promoted=promoted,summary=reports,per_seed=by_seed,per_user=user_means,per_seed_user=formal,
               development_per_user=dev,paired=comparison+control,seed42_replayed=True,provenance=provenance))
    print('CONFIRMATION',json.dumps(dict(calibration_promoted=promoted,development=dev_summary,primary=[r for r in reports if r['arm']=='P3'])),flush=True)
