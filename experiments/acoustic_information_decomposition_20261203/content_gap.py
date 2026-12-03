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


def run(_out, private, models, tasks, users, words, _roles, _prov, indices, _confirmed):
    with np.load(SOURCE/'acc_private.npz') as source:
        ordinal = source['ordinal'][indices]
    _, _, _, history = tasks[-1]
    history = history[~np.isin(words[history], EN+ZH)]
    rows, audit = [], []
    spaces_by_model = {(arm,seed):training_spaces(private,arm,
                       {key:z for key,z in models[arm].items() if key[1]==seed})
                       for arm in ('ACC','P3') for seed in study.ev.SEEDS}
    for stage, pool in [('dev',np.flatnonzero(np.isin(words,DEV))),('history',history)]:
        for k in (2,4):
            eligible = [word for word in np.unique(words[pool])
                        if all(np.count_nonzero((users[pool] == uid) & (words[pool] == word)) > k
                               for uid in study.ev.USERS)]
            cross_words = study.GALLERY[:k]
            cross = np.array([[np.flatnonzero((words==w)&(users==u)&(ordinal==0))[0]
                              for w in cross_words] for u in study.ev.USERS])
            for word in eligible:
                query = pool[(words[pool]==word)&(ordinal[pool]>=k)]
                same = np.array([np.flatnonzero((users==u)&(words==word)&(ordinal<k))
                                 for u in study.ev.USERS])
                assert same.shape == cross.shape == (10,k)
                assert not np.isin(query,np.r_[same.ravel(),cross.ravel()]).any()
                assert not np.isin(words[query],words[cross]).any()
                assert np.array_equal(np.unique(users[query]),study.ev.USERS)
                audit.append(dict(stage=stage,K=k,word=int(word),queries=len(query)))
                for arm in ('ACC','P3'):
                    for seed in study.ev.SEEDS:
                        spaces = spaces_by_model[arm,seed]
                        # A single prototype works with both budgets and keeps score construction identical.
                        score = [make_scorer(spaces,{f:{} for f in spaces},r,'single')(query)
                                 for r in (same,cross)]
                        for j,uid in enumerate(study.ev.USERS):
                            y=users[query]==uid
                            a,b=[independent_metrics(y,z[:,j],0.)['EER'] for z in score]
                            rows.append(dict(stage=stage,K=k,word=int(word),arm=arm,seed=seed,
                                             user=int(uid),same=a,cross=b,gap=b-a))
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(261203)
    summary=[]
    for stage in ('dev','history'):
        for k in (2,4):
            payload=[r for r in audit if r['stage']==stage and r['K']==k]
            for arm in ('ACC','P3'):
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
                         gap_user95=np.quantile(values[boot,2].mean(1),[.025,.975]).tolist()))
    write_json(OUT/'summary_public.json',dict(metrics=['EER_same','EER_cross','gap'],summary=summary,
               query_audit=audit,per_user_seed_word=rows))
    print(summary,flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        study.ev.run(coverage_confirmation=True,coverage_runner=run)
