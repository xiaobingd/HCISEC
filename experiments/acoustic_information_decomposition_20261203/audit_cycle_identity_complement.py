"""Audit identity rankings added by direct and cyclic CycleGAN embeddings."""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
import torch
from threadpoolctl import threadpool_limits

import cycle_training_protocol_controls as controls
import independent_original_vr_cycle as original
import replay_original_vr_cycle as replay
import train_full_independent_cycle as full


OUT = controls.OUT / 'cycle_identity_complement'


def complement(acc, branch, truth, ncal, direct=None):
    """Remove the linear dependence on ACC before learning a two-score verifier."""
    reference = [acc.ravel()] if direct is None else [acc.ravel(), direct.ravel()]
    a, b = np.column_stack(reference), branch.ravel()
    count = ncal * acc.shape[1]
    scaler = StandardScaler().fit(a[:count])
    a = scaler.transform(a)
    nuisance = Ridge(alpha=1.).fit(a[:count], b[:count])
    x = np.column_stack((a, b - nuisance.predict(a)))
    norm = StandardScaler().fit(x[:count])
    x = norm.transform(x)
    classifier = LogisticRegression(C=1., class_weight='balanced').fit(
        x[:count], truth[:ncal].ravel())
    return classifier.decision_function(x).reshape(acc.shape), classifier.coef_.ravel().tolist()


def ranking(a, b, y, words):
    """Count corrected and reversed same-word genuine/impostor orderings."""
    per_word = {}
    for word in np.unique(words):
        rows = words == word
        before = a[rows][y[rows]][:, None] - a[rows][~y[rows]]
        after = b[rows][y[rows]][:, None] - b[rows][~y[rows]]
        per_word[int(word)] = dict(pairs=int(before.size),
                                   corrected=int(((before < 0) & (after > 0)).sum()),
                                   reversed=int(((before > 0) & (after < 0)).sum()))
    return per_word


def audit(views, targets, setup):
    users, words, vocab, enroll, cal, query = setup
    ncal = len(cal)
    ids = np.r_[cal, query]
    truth = users[ids, None] == targets

    def score(v):
        return controls.score(v, users, vocab, enroll, ids, words, 3, 'per_word', targets)

    acc = score(views['ACC'])
    scores = {'ACC': acc}
    coeff = {}
    branch_scores = {arm: score(views[arm]) for arm in ('input256', 'cycle256')}
    for arm in ('input256', 'cycle256'):
        scores[arm + '_concat'] = score(np.concatenate((views['ACC'], .5 * views[arm]), axis=-1) / np.sqrt(1.25))
        scores[arm + '_residual'], coeff[arm] = complement(acc, branch_scores[arm], truth, ncal)
    scores['cycle_after_direct'], coeff['cycle_after_direct'] = complement(
        acc, branch_scores['cycle256'], truth, ncal, direct=branch_scores['input256'])
    result = {}
    for name, all_scores in scores.items():
        neg = all_scores[:ncal][~truth[:ncal]]
        cut = np.nextafter(np.quantile(neg, .95, method='higher'), np.inf)
        per_target = []
        for i, uid in enumerate(targets):
            y = truth[ncal:, i]
            reference = scores['input256_residual'] if name == 'cycle_after_direct' else acc
            a, b = reference[ncal:, i], all_scores[ncal:, i]
            metrics = replay.metrics(b, y, cut)
            per_target.append(dict(user=int(uid), **metrics,
                                   rank_changes=ranking(a, b, y, words[query])))
        counts = [row for owner in per_target for row in owner['rank_changes'].values()]
        result[name] = dict(macro={k: float(np.mean([row[k] for row in per_target]))
                                  for k in ('far', 'frr', 'eer', 'auc', 'hter')},
                            rank_changes={k: sum(row[k] for row in counts)
                                          for k in ('pairs', 'corrected', 'reversed')},
                            per_target=per_target)
    return dict(results=result, calibration_examples=ncal, residual_coefficients=coeff,
                rank_comparator={'cycle_after_direct': 'input256_residual', 'default': 'ACC'})


def full_u01(base, d, ix, used):
    fit = ix['fit'][d['user'][ix['fit']] == 1]
    with np.load(original.OUT / 'frontend_private.npz') as front:
        np.testing.assert_array_equal(front['sample_id'], d['sample_id'])
        raw = torch.from_numpy(front['acc'])
    model = torch.load(full.OUT / 'owner01_full_private.pt', map_location='cpu', weights_only=True)
    assert model['owner'] == 1 and model['steps'] == 4550
    g, f = original.GeneratorAccToAudio().eval(), original.GeneratorAudioToAcc().eval()
    g.load_state_dict(model['G'])
    f.load_state_dict(model['F'])
    views = {'ACC': base[:1]}
    for name, val in zip(('input256', 'cycle256'), original.encoding(
            g, f, original.scale(raw, fit)[np.r_[fit, used]])):
        scale = StandardScaler().fit(val[:len(fit)])
        views[name] = replay.unit(scale.transform(val[len(fit):]))[None]
    return views


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as d:
        meta = {k: d[k] for k in ('sample_id', 'user', 'word', 'role')}
    ix = replay.split(meta)
    used, *setup = controls.protocol(meta)
    assert not np.intersect1d(used, ix['fit']).size
    with np.load(controls.BASELINE / 'backend_views_private.npz') as cached:
        np.testing.assert_array_equal(cached['sample_id'], meta['sample_id'][used])
        views = {k: cached[k] for k in ('ACC', 'input256', 'cycle256')}
    for name in ('input256', 'cycle256'):
        recovered = (np.sqrt(1.25) * views[name][:, :, :views['ACC'].shape[-1]])
        np.testing.assert_allclose(recovered, views['ACC'], atol=1e-6, rtol=0)
        views[name] = views[name][:, :, views['ACC'].shape[-1]:] * (np.sqrt(1.25) / .5)
    output = {'pilot_ten': audit(views, tuple(range(1, 11)), setup),
              'pilot_u01': audit({k: v[:1] for k, v in views.items()}, (1,), setup),
              'full_u01': audit(full_u01(views['ACC'], meta, ix, used), (1,), setup)}
    replay.write(OUT / 'summary_public.json', output)
    for cohort, result in output.items():
        for arm, values in result['results'].items():
            print(cohort, arm, values['macro'], values['rank_changes'], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        main()
