"""Registration perturbation check on frozen P3, ACC and both training mismatches."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import evaluate_word_transfer as ev
from audio_mechanism_three_rounds import OUT
from context import DEV
from matched_k12_coverage import GALLERIES,EN,ZH,make_scorer,write_json
from operating_targets import aggregate,threshold,training_spaces
from verify import independent_metrics


def run(out,private,models,tasks,u,w,roles,provenance,ii,confirmation):
    gallery=GALLERIES['both_alt_zh']
    rng=np.random.default_rng(20261203)
    registrations=[np.array([np.concatenate([rng.choice(np.flatnonzero((u==uid)&(w==v)),3,replace=False)
                          for v in gallery]) for uid in ev.USERS]) for _ in range(32)]
    assert all(np.unique(g).size==120 for g in registrations)
    _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],EN+ZH)]
    splits=[('dev',np.flatnonzero(np.isin(w,[a for a in DEV if a!=v])),np.flatnonzero(w==v)) for v in DEV]+[('history',cal,q)]
    assert all(not (set(w[c])&set(w[t]) or set(gallery)&set(w[np.r_[c,t]])) for _,c,t in splits)
    compact=[];users=[]
    for arm in ev.ARMS:
        sums={}
        for seed in ([42] if arm=='ACC' else ev.SEEDS):
            sp=training_spaces(private,arm,{k:z for k,z in models[arm].items() if k[1]==seed})
            for draw,reg in enumerate(registrations):
                score=make_scorer(sp,{f:{} for f in sp},reg,'dual')
                for stage,c,t in splits:
                    cut=threshold(score(c),u[c],'far5');values=score(t)
                    for j,uid in enumerate(ev.USERS):
                        if uid==5:continue
                        m=independent_metrics(u[t]==uid,values[:,j],cut)
                        sums.setdefault((stage,draw,uid),[]).append(m)
        for (stage,draw,uid),ms in sums.items():
            users.append(dict(stage=stage,draw=draw,user=int(uid),arm=arm,**aggregate(ms)))
        for stage in ('dev','history'):
            for draw in range(len(registrations)):
                compact.append(dict(stage=stage,draw=draw,arm=arm,**aggregate([r for r in users if
                    r['draw']==draw and r['stage']==stage and r['arm']==arm])))
        print('draws done',arm,flush=True)
    write_json(OUT/'round4.json',dict(protocol='32 shared draws from same four enrollment recordings per person. K=12; no draw selection. Recalibrate each arm/draw on same calibration windows. Draws are correlated sensitivity checks.',draws=compact,per_user_draw=users))


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):ev.run(coverage_confirmation=True,coverage_runner=run)
