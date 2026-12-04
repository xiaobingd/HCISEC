"""Fixed-query controls for head sharing, enrollment count and calibration."""
import itertools

import numpy as np
from sklearn.svm import SVC

import optimize_strict_sameword_backend as backend
import replay_original_vr_cycle as replay


OUT = replay.ROOT / 'outputs/vr_independent_cycle_p0_p3'
BASELINE = replay.ROOT / 'outputs/vr_independent_original_cyclegan'


def protocol(d):
    ix = replay.split(d)
    used = np.r_[ix['reg'], ix['cal'], ix['sameword']]
    nreg, ncal = len(ix['reg']), len(ix['cal'])
    users, words = d['user'][used], d['word'][used]
    vocab = np.unique(words[:nreg])
    enrollment = np.empty((10, len(vocab), 4), dtype=int)
    calibration = []
    for i, uid in enumerate(backend.USERS):
        for j, word in enumerate(vocab):
            mask = (users == uid) & (words == word)
            reg = np.flatnonzero(mask[:nreg])
            cal = np.flatnonzero(mask[nreg:nreg + ncal]) + nreg
            assert len(reg) == 3 and len(cal) == 2
            enrollment[i, j] = np.r_[reg, cal[0]]
            calibration.append(cal[1])
    calibration = np.array(calibration)
    query = np.arange(nreg + ncal, len(used))
    evaluation = np.r_[calibration, query]
    assert len(np.unique(np.r_[enrollment.ravel(), evaluation])) == len(used)
    return used, users, words, vocab, enrollment, calibration, query


def score(view, users, vocab, enrollment, evaluation, words, k, mode, targets=backend.USERS):
    out = np.empty((len(evaluation), len(targets)))
    for column, uid in enumerate(targets):
        i = uid - 1
        if mode == 'shared':
            ids = enrollment[:, :, :k].ravel()
            model = SVC(C=10, gamma='scale', class_weight='balanced').fit(view[i, ids], users[ids] == uid)
            out[:, column] = model.decision_function(view[i, evaluation])
        else:
            for j, w in enumerate(vocab):
                ids = enrollment[:, j, :k].ravel()
                at = words[evaluation] == w
                model = SVC(C=10, gamma='scale', class_weight='balanced').fit(view[i, ids], users[ids] == uid)
                out[at, column] = model.decision_function(view[i, evaluation[at]])
    return out


def evaluate(scores, y, ncal, target, personal):
    ref, cal_truth = scores[:ncal], y[:ncal]
    negatives = [s[~t] for s, t in zip(ref.T, cal_truth.T)] if personal else [ref[~cal_truth]] * 10
    thresholds = [np.nextafter(np.quantile(x, 1 - target, method='higher'), np.inf) for x in negatives]
    keys = ('far', 'frr', 'hter', 'eer', 'auc')
    out = []
    for u, s, t, cut, bg in zip(backend.USERS, scores[ncal:].T, y[ncal:].T, thresholds, negatives):
        out.append(dict(user=int(u), calibration_negatives=len(bg), **replay.metrics(s, t, cut)))
    return {str(n): {k: float(np.mean([r[k] for r in out if n == 10 or r['user'] != 5]))
                    for k in keys} for n in (10, 9)} | {'per_user': out}


def main():
    OUT.mkdir(exist_ok=True)
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as raw:
        d = {k: raw[k] for k in ('user', 'word', 'role', 'sample_id')}
    used, users, words, vocab, enroll, cal, query = protocol(d)
    evaluation = np.r_[cal, query]
    y = users[evaluation, None] == backend.USERS
    with np.load(BASELINE / 'backend_views_private.npz') as stored:
        np.testing.assert_array_equal(stored['sample_id'], d['sample_id'][used])
        views = {k: stored[k] for k in ('ACC', 'cycle256')}
    result = {}
    for feat, k, mode in itertools.product(views, range(1, 5), ('per_word', 'shared')):
        value = score(views[feat], users, vocab, enroll, evaluation, words, k, mode)
        for personal in (False, True):
            name = f'{feat}_{mode}_K{k}_{"personal" if personal else "global"}'
            result[name] = evaluate(value, y, len(cal), .05, personal)
            print(name, result[name]['10'], flush=True)
    replay.write(OUT / 'p1_p3_public.json', dict(checkpoint_steps=24, cal_windows=len(cal),
                 query_windows=len(query), words=len(vocab), results=result))


if __name__ == '__main__':
    main()
