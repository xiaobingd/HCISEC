"""Registration-only weight selection for independent white scores."""
import argparse
import json
import numpy as np
import torch
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import evaluate_cycle_three_bottlenecks as bottlenecks
import evaluate_all40_cycle_score_fusion as fusion

base = bottlenecks.base

def read_scores(owner, raw, acc, users, words, enrollment, evaluation):
    fit = enrollment.ravel()
    assert not np.intersect1d(fit, evaluation).size
    z = np.stack([StandardScaler().fit(raw[fit,i]).transform(raw[:,i]) for i in range(3)], axis=1)
    shared, _ = bottlenecks.fit_projection(z, enrollment, users, 1.)
    rows = enrollment[:,:,0].ravel()
    def white_score(values):
        view = base.matched.pure.white_with_anchor(values[rows], users[rows], words[rows], values)[0]
        return base.matched.score_owner(view, None, owner, base.WORDS, enrollment, evaluation, words)
    return dict(acc=white_score(acc), aligned=white_score(shared))

def run(owner):
    ids, users, words, enrollment, cal, query = base.protocol()
    raw = bottlenecks.extract(owner, bottlenecks.mei.three_axis_acc(ids), enrollment[owner-1].ravel())
    folds = []
    for take in (1,2,3):
        held = enrollment[:,:,take-1].ravel()
        reg = np.delete(enrollment, take-1, axis=2)
        with np.load(fusion.OUT/f'fold{take}'/'acc_enrollment_embeddings_private.npz') as data:
            np.testing.assert_array_equal(data['sample_id'], ids)
            acc = data['embedding']
        folds.append((read_scores(owner,raw,acc,users,words,reg,held), users[held]==owner))
    weight, candidates = fusion.choose(folds,'aligned')
    acc = base.train_acc(ids, users, enrollment)
    scores = read_scores(owner,raw,acc,users,words,enrollment,np.r_[cal,query])
    ycal, y = users[cal]==owner, users[query]==owner
    results={}
    for name, alpha in [('ACC',0.),('selected',weight),('fixed025',.25)]:
        c,q = np.split(scores['acc']+alpha*scores['aligned'],[len(cal)])
        cut = fusion.threshold(c,ycal)
        current_errors = (q>=cut)!=y
        metric = base.replay.metrics(q,y,cut)
        if name=='ACC':
            baseline_error=current_errors
            target_far=metric['far']
        far,tar,_ = roc_curve(y,q,drop_intermediate=False)
        metric.update(frr_at_baseline_query_far=float(1-tar[far<=target_far+1e-12].max()),
                      false_accept=int((current_errors&~y).sum()), false_reject=int((current_errors&y).sum()),
                      corrected_reject=int((baseline_error&~current_errors&y).sum()),
                      new_reject=int((~baseline_error&current_errors&y).sum()),
                      corrected_accept=int((baseline_error&~current_errors&~y).sum()),
                      new_accept=int((~baseline_error&current_errors&~y).sum()))
        results[name]=metric
    return dict(owner=owner,words=40,weight=weight,candidates=candidates,results=results,
                fold_gan='frozen full registration GAN; held take excluded from projection, whitening and template',
                fold_acc='encoder refit on remaining two takes',cal_takes=[4,5],query_takes=[6,7,8])

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owners',required=True,nargs='+',type=int,choices=range(1,11))
    args=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for owner in args.owners:
            print('RESULT '+json.dumps(run(owner)),flush=True)
