"""Select symmetric pairwise acoustic evidence using held training words only."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import evaluate_word_transfer as ev
from acoustic_state_geometry import prototypes
from context import ROOT, CACHE, SOURCE, OPT, DEV, FOLDS
from coverage_confirmation import tail_summary
from matched_k12_coverage import write_json
from operating_targets import FIELDS, threshold, training_spaces
from statistics import paired
from verify import independent_metrics

OUT = ROOT / 'outputs/vr261202_pairwise_acoustic_routing'
ARMS = ('P3','P4','P5')
SEEDS = (42,43,44)


def training_loss(z, users, words, held):
    """Per-pair binary loss on one word. All preprocessing uses the other words."""
    support_words = np.unique(words[words != held])
    cells = [[z[(users==uid)&(words==word)] for word in support_words] for uid in ev.USERS]
    means = np.array([[cell.mean(0) for cell in row] for row in cells])
    residual = (means - means.mean(1,keepdims=True)).reshape(-1,z.shape[1])
    _, singular, axes = np.linalg.svd(residual,full_matrices=False)
    var = (singular**2).sum()/z.shape[1]
    correction = (1/np.sqrt(1+singular**2/var)-1)[:,None]*axes
    def transform(x):
        return ev.unit(x + (x @ axes.T) @ correction)
    centers = np.array([[transform(cell).mean(0) for cell in row] for row in cells])
    anchor = ev.unit(centers.mean(1))
    centers = ev.unit(ev.unit(centers) + anchor[:,None])
    query = words==held
    values = np.einsum('nd,ukd->nuk',transform(z[query]),centers).max(2)
    by_user = []
    for i,uid in enumerate(ev.USERS):
        s = values[users[query]==uid]
        by_user.append(np.logaddexp(0, (s-s[:,i,None])/.10).mean(0))
    loss = np.stack(by_user)
    return (loss + loss.T)/2


def routed_score(base, expert, weight):
    base_gap = base[:,:,None]-base[:,None,:]
    expert_gap = expert[:,:,None]-expert[:,None,:]
    gap = (1-weight)*base_gap + weight*expert_gap
    assert np.allclose(gap,-gap.transpose(0,2,1))
    diag = np.arange(len(ev.USERS))
    gap[:,diag,diag] = np.inf
    return gap.min(2)


def experiment(out,private,models,tasks,u,w,roles,provenance,ii,confirmation=False):
    OUT.mkdir(exist_ok=True)
    protocol = dict(seeds=SEEDS,arms=ARMS,registration_words=[20,21,22,35],K=12,
        selection='12 balanced word-level contests for each unordered identity pair using cross-word binary log loss, temperature .10. Fit held fold comprises four words unseen by the respective encoder; query held word, whitening and gallery trained on only the other three. Query identity labels only access training-pool outcomes.',
        shrinkage='Beta(2,2) shrinkage of the fraction of word wins; weight=max(0,2*posterior_mean-1). 45 symmetric weights, fixed across queries. No repeat treated as a word vote.',
        controls='pure ACC, always P3, P3 with the same mean weight on every pair, P4 and P5 independently fitted by identical rule. P3 correct training Audio, P4 same-word other identity, P5 same-user same-word wrong window.',
        promotion='P3 pair must improve FAR, FRR, EER, HTER and AUC over pure ACC; HTER additionally lower than P3 fixed mean, P4 pair, P5 pair. If gate passes, historical results for all controls. Identity-level paired inference.',
        scoring='average class-wise cosine over three fold models, weighted pairwise genuine-rival differences, then minimum across nine rivals. Full-weight reproduces old decision rule. Per split recalibrate pooled impostor Q95.',
        data='ten known users, single ACC-only 3s query, fixed K12 ACC-only enrollment. Development 197 windows in four word rotations, formal 647 historical windows, 233 separate calibration windows.')
    write_json(OUT/'protocol_public.json',protocol)
    with np.load(SOURCE/'acc_private.npz') as data,np.load(CACHE/'reference_embeddings_private.npz') as ref:
        indices = ref['indices']
        assert np.array_equal(indices,np.flatnonzero(np.isin(data['word'],OPT))) and not np.isin(indices,ii).any()
        tu,tw = data['user'][indices], data['word'][indices]
        raw = ref['embeddings']
    reg = np.array([[i for word in protocol['registration_words'] for i in
                     np.flatnonzero((u==uid)&(w==word))[:3]] for uid in ev.USERS])
    assert reg.shape==(10,12) and len(np.unique(reg))==120
    bank, losses, weights = {}, {}, {}
    diag = np.eye(len(ev.USERS),dtype=bool)
    for seed in SEEDS:
        for arm in ('ACC',*ARMS):
            if arm=='ACC' and seed!=42:
                bank[arm,seed],losses[arm,seed] = bank[arm,42],losses[arm,42]
                continue
            eval_z = {(f,seed):models[arm][f,seed] for f in range(3)}
            spaces = training_spaces(private,arm,eval_z)
            bank[arm,seed] = []
            loss = []
            for f,(_,z,_,anchor) in spaces.items():
                bank[arm,seed].append((z,prototypes(z,anchor,reg)))
                train = raw[f].astype(float)
                if arm!='ACC':
                    with np.load(private/f'seed{seed}'/f'predictions_fold{f}_private.npz') as pred:
                        assert np.array_equal(indices,pred['indices'])
                        train = ev.unit(np.concatenate([train,.5*ev.unit(pred[arm])],axis=1))
                fit = np.isin(tw,FOLDS[f])
                loss += [training_loss(train[fit],tu[fit],tw[fit],v) for v in FOLDS[f]]
            losses[arm,seed] = np.stack(loss)
            if arm!='ACC':
                d = losses['ACC',seed]-losses[arm,seed]
                assert d.shape==(12,10,10)
                # Exact ties get half a win.
                wins = (d>0).sum(0)+.5*(d==0).sum(0)
                weight = np.maximum(0,2*(wins+2)/(len(d)+4)-1)
                weight[diag]=0
                weights[arm,seed]=weight
    routes = [dict(arm=arm,seed=seed,assigned_pairs=int(np.count_nonzero(weights[arm,seed])/2),
                   mean_weight=float(weights[arm,seed][~diag].mean())) for arm in ARMS for seed in SEEDS]
    rows = []
    def evaluate(splits,stage):
        summary = {}
        for label in ('ACC','P3_full','P3_mean','P3_pair','P4_pair','P5_pair'):
            arm = label.split('_')[0]
            group = []
            for seed in SEEDS:
                for split,cal,query in splits:
                    assert not set(w[reg].ravel())&set(w[np.r_[cal,query]]) and not set(w[cal])&set(w[query])
                    def calculate(ix):
                        def raw_score(name):
                            return np.mean([np.einsum('nd,ukd->nuk',z[ix],p).max(2)
                                for z,p in bank[name,seed]],axis=0)
                        baseline = raw_score('ACC')
                        if arm=='ACC':
                            return ev.margin(baseline)
                        acoustic = raw_score(arm)
                        weight = weights[arm,seed]
                        if label.endswith('_full'):
                            return ev.margin(acoustic)
                        if label.endswith('_mean'):
                            weight = weight[~diag].mean()
                        return routed_score(baseline,acoustic,weight)
                    cutoff = threshold(calculate(cal),u[cal],'far5')
                    score = calculate(query)
                    for j,uid in enumerate(ev.USERS):
                        group.append(dict(rule=label,stage=stage,seed=seed,task=split,user=int(uid),
                            **independent_metrics(u[query]==uid,score[:,j],cutoff)))
            rows.extend(group)
            summary[label]=tail_summary(group)
        return summary

    dev = [(str(v),np.flatnonzero(np.isin(w,[a for a in DEV if a!=v])),np.flatnonzero(w==v)) for v in DEV]
    assert sum(len(q) for _,_,q in dev)==197
    summary = evaluate(dev,'dev')
    candidate, pure = summary['P3_pair'],summary['ACC']
    promoted = all(candidate[k]<pure[k] for k in ('FAR','FRR','EER','HTER')) and candidate['AUC']>pure['AUC'] and all(
        candidate['HTER']<summary[control]['HTER'] for control in ('P3_mean','P4_pair','P5_pair'))
    write_json(OUT/'dev_selection_public.json',dict(development=summary,promoted=promoted,routes=routes))
    historical = {}
    if promoted:
        _,_,cal,query = tasks[-1]
        query = query[~np.isin(w[query],[3,9,35,36])]
        assert len(cal)==233 and len(query)==647
        historical = evaluate([('historical',cal,query)],'historical')
    stats = []
    for stage in sorted({r['stage'] for r in rows}):
        stats.extend(dict(stage=stage,**r) for r in paired([r for r in rows if r['stage']==stage],
                     'rule','P3_pair',['ACC','P3_full','P3_mean','P4_pair','P5_pair'],FIELDS))
    write_json(OUT/'results_public.json',dict(development=summary,historical=historical,per_user_seed=rows,paired=stats,routes=routes))
    print('DEVELOPMENT',summary,'PROMOTED',promoted,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        ev.run(coverage_confirmation=True,coverage_runner=experiment)
