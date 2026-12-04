"""Select a score fusion and working point on calibration words only."""
import itertools
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import replay_original_vr_cycle as exp
from summarize_independent_original_vr_cycle import METHODS

OUT=exp.ROOT/'outputs/vr_independent_original_cyclegan'
USERS=np.arange(1,11)


def condition(cal,scores,truth,choice):
    """Shrink each claim's negative location towards the cohort location."""
    weights,shrink,target=choice
    ref=cal@weights
    z=scores@weights
    centers=np.array([ref[~truth[:,i],i].mean() for i in range(10)])
    offset=shrink*(centers-centers.mean())
    ref=ref-offset
    cutoff=np.nextafter(np.quantile(ref[~truth],1-target,method='higher'),np.inf)
    return z-offset>=cutoff


def errors(accepted,truth):
    return np.stack([np.sum(accepted&~truth,axis=0)/(~truth).sum(0),
                     np.sum(~accepted&truth,axis=0)/truth.sum(0)],axis=1)


def logistic_scores(cal, scores, truth, strength):
    """Fit a shared backend across claims, with claim-local impostor centering."""
    center = np.array([cal[~truth[:, i], i].mean(axis=0) for i in range(cal.shape[1])])
    train = (cal - center).reshape(-1, cal.shape[-1])
    scaler = StandardScaler().fit(train)
    model = LogisticRegression(C=strength, class_weight="balanced", max_iter=500)
    model.fit(scaler.transform(train), truth.ravel())
    fn = lambda values: model.decision_function(scaler.transform(values)).reshape(-1, cal.shape[1])
    return fn(train), fn((scores - center).reshape(-1, cal.shape[-1]))


def decision(ref, scores, truth, target):
    cutoff = np.nextafter(np.quantile(ref[~truth], 1 - target, method="higher"), np.inf)
    return scores >= cutoff


def run():
    with np.load(exp.DATA/'paired_raw_acc_private.npz') as raw:
        d={k:raw[k] for k in ('user','word','role','sample_id')}
    ix=exp.split(d)
    order=np.r_[ix['cal'],ix['sameword']]
    n=len(ix['cal'])
    shapes=[]
    for user in USERS:
        with np.load(OUT/f'owner{user:02}_n24_scores_private.npz') as f:
            assert np.array_equal(f['users'],d['user'][order])
            assert int(f['calibration_count'])==n
            shapes.append(np.column_stack([f[a] for a in METHODS]))
    x=np.stack(shapes,axis=1)
    words=d['word'][order[:n]]
    y=d['user'][order,None]==USERS
    cal,test=x[:n],x[n:]
    cy,ty=y[:n],y[n:]
    grid=[((a/4,b/4,c/4),s,t) for a,b,c in itertools.product(range(5),repeat=3)
          if a+b+c==4 for s in (0,.5,1) for t in (.03,.04,.05,.06,.07)]
    baseline=((1.,0.,0.),0.,.05)

    def cv(choice):
        decisions=np.empty(cy.shape,dtype=bool)
        for word in np.unique(words):
            query=words==word
            decisions[query]=condition(cal[~query],cal[query],cy[~query],choice)
        return errors(decisions,cy).mean(0)

    rates=cv(baseline)
    evaluated=[(choice,cv(choice)) for choice in grid if choice!=baseline]
    goals=np.array([.005,.01])
    clear=[(c,e) for c,e in evaluated if np.all(rates-e>=goals)]
    both=[(c,e) for c,e in evaluated if np.all(rates-e>0)]
    eligible=clear or both or evaluated
    chosen,dev=min(eligible,key=lambda item: (
        -np.min((rates-item[1])/goals),item[1].mean(),item[0]))
    logistic_dev = []
    for strength in (.01, .1, 1.):
        folds = []
        for word in np.unique(words):
            q = words == word
            ref, query = logistic_scores(cal[~q], cal[q], cy[~q], strength)
            folds.append((q, ref, query))
        for target in (.03, .04, .05, .06, .07):
            accepted = np.empty(cy.shape, dtype=bool)
            for q, ref, query in folds:
                accepted[q] = decision(ref, query, cy[~q], target)
            logistic_dev.append(((strength, target), errors(accepted, cy).mean(0)))
    logistic_choice, logistic_rates = min(logistic_dev, key=lambda item: (
        -np.min((rates-item[1])/goals),item[1].mean(),item[0]))
    # Model/policy selection ends here. Test evaluation runs once on the frozen choices.
    policy=dict(baseline=baseline,chosen=chosen,calibration_lowo_baseline=rates.tolist(),
                calibration_lowo_chosen=dev.tolist(),met_both_large_development_targets=bool(clear),
                candidates=len(evaluated),goals=goals.tolist(),held_words=len(np.unique(words)),
                selected_both_improved=bool(both),policy='fixed simplex grid and negative-score centering, leave-one-calibration-word-out',
                logistic_choice=logistic_choice, logistic_calibration_lowo=logistic_rates.tolist())
    exp.write(OUT/'frozen_score_policy_public.json',policy)
    base=errors(condition(cal,test,cy,baseline),ty)
    opt=errors(condition(cal,test,cy,chosen),ty)
    ref, query = logistic_scores(cal, test, cy, logistic_choice[0])
    log = errors(decision(ref, query, cy, logistic_choice[1]), ty)
    rng=np.random.default_rng(261204)
    per={}
    for count in (10,9):
        ids=np.flatnonzero((USERS!=5) if count==9 else np.ones(10,dtype=bool))
        delta=base[ids]-opt[ids]
        draws=rng.integers(0,count,(10000,count))
        per[str(count)]={'baseline':base[ids].mean(0).tolist(),'candidate':opt[ids].mean(0).tolist(),
                         'benefit':delta.mean(0).tolist(), 'logistic':log[ids].mean(0).tolist(),
                         'user95':np.quantile(delta[draws].mean(1),[.025,.975],axis=0).tolist()}
    exp.write(OUT/'score_policy_public.json',dict(policy=policy,metrics=['FAR','FRR'],results=per,
              per_user=[dict(user=int(u),baseline=a.tolist(),candidate=b.tolist(),logistic=l.tolist())
                        for u,a,b,l in zip(USERS,base,opt,log)]))
    print(json.dumps(dict(policy=policy,results=per),indent=2))


if __name__=='__main__':
    run()
