"""Matched-query, strictly same-word versus disjoint-word enrollment gap."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import run as study
from context import DEV, SOURCE
from matched_k12_coverage import EN, ZH, make_scorer, write_json
from operating_targets import training_spaces
from verify import independent_metrics

OUT = study.OUT.parent/'vr_cross_content_gap'


def run(_out, private, models, tasks, users, words, _roles, _prov, indices, _confirmed,
        extra_spaces=None, output=OUT):
    with np.load(SOURCE/'acc_private.npz') as source:
        ordinal = source['ordinal'][indices]
    _, _, calibration, history = tasks[-1]
    history = history[~np.isin(words[history], EN+ZH)]
    rows, audit, calibration_audit = [], [], {}
    spaces_by_model = {(arm,seed):training_spaces(private,arm,
                       {key:z for key,z in models[arm].items() if key[1]==seed})
                       for arm in ('ACC','P3') for seed in study.ev.SEEDS}
    if extra_spaces:
        spaces_by_model.update(extra_spaces)
    arms = tuple(dict.fromkeys(arm for arm,_ in spaces_by_model))
    for stage, pool in [('dev',np.flatnonzero(np.isin(words,DEV))),('history',history)]:
        for k in (2,4):
            eligible = [word for word in np.unique(words[pool])
                        if all(np.count_nonzero((users[pool] == uid) & (words[pool] == word)) > k
                               for uid in study.ev.USERS)]
            cross_words = study.GALLERY[:k]
            cross = np.array([[np.flatnonzero((words==w)&(users==u)&(ordinal==0))[0]
                              for w in cross_words] for u in study.ev.USERS])
            calibration_tasks = []
            for w in np.unique(words[calibration]):
                reg = [np.flatnonzero((users==u)&(words==w)&(ordinal<k)) for u in study.ev.USERS]
                queries = calibration[(words[calibration]==w)&(ordinal[calibration]>=k)]
                if all(len(r)==k for r in reg) and len(queries):
                    calibration_tasks.append((np.array(reg),queries))
            assert calibration_tasks
            calibration_sources = np.unique(np.concatenate([users[q] for _,q in calibration_tasks]))
            calibration_audit[k] = dict(calibration_windows=sum(len(q) for _,q in calibration_tasks),
                                        calibration_source_count=len(calibration_sources))
            def scores(reg, query, spaces):
                return make_scorer(spaces,{f:{} for f in spaces},reg,'single')(query)

            cutoffs = {}
            for key,spaces in spaces_by_model.items():
                cutoffs[key] = [
                    float(np.nextafter(np.quantile(np.concatenate([
                        scores(reg if same else cross,q,spaces)[users[q,None]!=study.ev.USERS]
                        for reg,q in calibration_tasks]),.95,method='higher'),np.inf))
                    for same in (True,False)]
            for word in eligible:
                query = pool[(words[pool]==word)&(ordinal[pool]>=k)]
                same = np.array([np.flatnonzero((users==u)&(words==word)&(ordinal<k))
                                 for u in study.ev.USERS])
                assert same.shape == cross.shape == (10,k)
                assert not np.isin(query,np.r_[same.ravel(),cross.ravel()]).any()
                assert not np.isin(words[query],words[cross]).any()
                assert np.array_equal(np.unique(users[query]),study.ev.USERS)
                audit.append(dict(stage=stage,K=k,word=int(word),queries=len(query)))
                for arm in arms:
                    for seed in study.ev.SEEDS:
                        if (arm,seed) not in spaces_by_model:
                            continue
                        spaces = spaces_by_model[arm,seed]
                        # A single prototype works with both budgets and keeps score construction identical.
                        score = [scores(r,query,spaces) for r in (same,cross)]
                        for j,uid in enumerate(study.ev.USERS):
                            y=users[query]==uid
                            a,b=[independent_metrics(y,z[:,j],cut)
                                 for z,cut in zip(score,cutoffs[arm,seed])]
                            rows.append(dict(stage=stage,K=k,word=int(word),arm=arm,seed=seed,
                                user=int(uid),same=a['EER'],cross=b['EER'],gap=b['EER']-a['EER'],
                                same_FAR=a['FAR'],same_FRR=a['FRR'],
                                cross_FAR=b['FAR'],cross_FRR=b['FRR']))
    output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(261203)
    summary=[]
    for stage in ('dev','history'):
        for k in (2,4):
            payload=[r for r in audit if r['stage']==stage and r['K']==k]
            for arm in arms:
                for size in (10,9):
                    ids=[u for u in study.ev.USERS if size==10 or u!=5]
                    selected=[r for r in rows if r['stage']==stage and r['K']==k and r['arm']==arm]
                    if not selected:
                        continue
                    values=np.array([[np.mean([r[m] for r in selected if r['user']==u])
                                      for m in ('same','cross','gap')] for u in ids])
                    boot=rng.integers(0,size,(10000,size))
                    summary.append(dict(stage=stage,K=k,arm=arm,targets=size,words=len(payload),
                         queries=sum(x['queries'] for x in payload),macro=values.mean(0).tolist(),
                         **calibration_audit[k],
                         rates={m:float(np.mean([r[m] for r in selected if r['user'] in ids]))
                                for m in ('same_FAR','same_FRR','cross_FAR','cross_FRR')},
                         gap_user95=np.quantile(values[boot,2].mean(1),[.025,.975]).tolist()))
    write_json(output/'calibrated_summary_local.json',dict(metrics=['EER_same','EER_cross','gap'],summary=summary,
               query_audit=audit,per_user_seed_word=rows))
    print(summary,flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        study.ev.run(coverage_confirmation=True,coverage_runner=run)
