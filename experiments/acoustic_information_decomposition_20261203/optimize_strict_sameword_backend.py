"""Tune registration weighting and verification backends on calibration words."""
import itertools

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from threadpoolctl import threadpool_limits

import independent_original_vr_cycle as independent
import replay_original_vr_cycle as replay
from optimize_independent_cycle_scores import errors, decision


OUT = independent.OUT
USERS = np.arange(1, 11)
VIEWS = ('ACC', 'input256', 'cycle256')
FAR_TARGETS = (.03, .04, .05, .06, .07)
BASE = ('ACC', 'rbf', 10., 'scale', 0.)


def view_cache(d, split, used):
    path = OUT / 'backend_views_private.npz'
    if path.exists():
        with np.load(path) as file:
            if np.array_equal(file['sample_id'], d['sample_id'][used]):
                return {name: file[name] for name in VIEWS}
    with np.load(OUT / 'frontend_private.npz') as frontend:
        np.testing.assert_array_equal(frontend['sample_id'], d['sample_id'])
        raw = torch.from_numpy(frontend['acc'])
    base = replay.base_embeddings()[used]
    views = []
    for uid in USERS:
        fit = split['fit'][d['user'][split['fit']] == uid]
        ckpt = torch.load(OUT / f'owner{uid:02}_n24_private.pt', map_location='cpu', weights_only=True)
        assert ckpt['owner'] == uid and ckpt['steps'] == 24
        g = independent.GeneratorAccToAudio().eval()
        f = independent.GeneratorAudioToAcc().eval()
        g.load_state_dict(ckpt['G'])
        f.load_state_dict(ckpt['F'])
        acc = independent.scale(raw, fit)
        result = [base]
        for encoded in independent.encoding(g, f, acc[np.r_[fit, used]]):
            scaled = StandardScaler().fit(encoded[:len(fit)]).transform(encoded[len(fit):])
            result.append(np.column_stack((base, .5 * replay.unit(scaled))) / np.sqrt(1.25))
        views.append(result)
        print('Extracted owner', uid, flush=True)
    views = {name: np.stack(block) for name, block in zip(VIEWS, zip(*views))}
    np.savez_compressed(path, **views, sample_id=d['sample_id'][used])
    return views


def agreement_weights(rows, strength):
    cosine = replay.unit(rows)
    similarity = cosine @ cosine.T
    agreement = (similarity.sum(axis=1) - np.diag(similarity)) / (len(rows) - 1)
    spread = np.ptp(agreement)
    if spread < 1e-8:
        return np.ones(len(rows))
    weight = 1 - strength * (agreement.max() - agreement) / spread
    return weight / weight.mean()


def score_word(reg, y, user_ids, query, config):
    _, kind, first, second, strength = config
    weight = agreement_weights(reg[y], strength)
    if kind == 'rbf':
        sample_weight = np.ones(len(reg))
        sample_weight[y] = weight
        model = SVC(C=first, gamma=second, class_weight='balanced')
        model.fit(reg, y, sample_weight=sample_weight)
        return model.decision_function(query)
    positive = replay.unit(np.average(reg[y], weights=weight, axis=0)[None])[0]
    negative = replay.unit(np.stack([reg[user_ids == i].mean(0) for i in np.unique(user_ids[~y])]))
    query = replay.unit(query)
    return query @ positive - first * (query @ negative.T).max(axis=1)


def scores(config, views, labels, words, nreg, rotation=0):
    output = np.empty((len(labels) - nreg, len(USERS)))
    vocabulary = np.unique(words[:nreg])
    for i, uid in enumerate(USERS):
        view = views[config[0]][i]
        for index, word in enumerate(vocabulary):
            enrolled = np.flatnonzero(words[:nreg] == vocabulary[(index + rotation) % len(vocabulary)])
            evaluated = np.flatnonzero(words[nreg:] == word)
            ids = labels[enrolled]
            assert np.all(np.unique(ids, return_counts=True)[1] == 3)
            output[evaluated, i] = score_word(view[enrolled], ids == uid, ids,
                                              view[nreg + evaluated], config)
    return output


def cross_validate(score, truth, words, targets):
    result = []
    for target in targets:
        accepted = np.empty(truth.shape, dtype=bool)
        for word in np.unique(words):
            mask = words == word
            accepted[mask] = decision(score[~mask], score[mask], truth[~mask], target)
        result.append(errors(accepted, truth).mean(0))
    return result


def evaluate(score, truth, ncal, target):
    keys = ('FAR', 'FRR', 'HTER', 'EER', 'AUC')
    cut = np.nextafter(np.quantile(score[:ncal][~truth[:ncal]], 1 - target, method='higher'), np.inf)
    rows = []
    for uid, s, y in zip(USERS, score[ncal:].T, truth[ncal:].T):
        m = replay.metrics(s, y, cut)
        rows.append({'user': int(uid), **{key: m[key.lower()] for key in keys}})
    return {str(n): {key: float(np.mean([r[key] for r in rows if n == 10 or r['user'] != 5]))
                     for key in keys} for n in (10, 9)} | {'per_user': rows}


def main():
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as raw:
        d = {k: raw[k] for k in ('user', 'word', 'role', 'sample_id')}
    split = replay.split(d)
    used = np.r_[split['reg'], split['cal'], split['sameword']]
    nreg, ncal = len(split['reg']), len(split['cal'])
    assert len(np.unique(d['sample_id'][used])) == len(used)
    views = view_cache(d, split, used)
    labels, words = d['user'][used], d['word'][used]
    truth = labels[nreg:, None] == USERS
    cal_words = words[nreg:nreg + ncal]
    cal_inputs = ({name: view[:, :nreg + ncal] for name, view in views.items()},
                  labels[:nreg + ncal], words[:nreg + ncal], nreg)
    cy = truth[:ncal]
    grid = [(view, 'rbf', c, gamma, w) for view, c, gamma, w in itertools.product(
        VIEWS, (.3, 2., 10.), ('scale', .2, 3.), (0., .65))]
    grid += [(view, 'prototype', margin, None, w) for view, margin, w in itertools.product(
        VIEWS, (0., .5, 1.), (0., .65))]
    baseline = cross_validate(scores(BASE, *cal_inputs), cy, cal_words, (.05,))[0]
    entries = []
    for config in grid:
        rates = cross_validate(scores(config, *cal_inputs), cy, cal_words, FAR_TARGETS)
        entries.extend((config, target, error) for target, error in zip(FAR_TARGETS, rates))

    def select(predicate):
        pool = [row for row in entries if predicate(row[0])]
        # Favor simultaneous reductions of 0.5 pp FAR and 1 pp FRR.
        return min(pool, key=lambda row: (-min((baseline - row[2]) / [.005, .01]),
                                           row[2].mean()))

    choices = {'ACC_RBF': (BASE, .05, baseline),
               'tuned_ACC_RBF': select(lambda c: c[:2] == ('ACC', 'rbf')),
               'tuned_Cycle_RBF': select(lambda c: c[0] != 'ACC' and c[1] == 'rbf'),
               'tuned_prototype': select(lambda c: c[1] == 'prototype')}
    policy = {name: dict(config=c, target=t, calibration_far_frr=e.tolist())
              for name, (c, t, e) in choices.items()}
    replay.write(OUT / 'backend_k3_frozen_public.json', policy)
    result = {}
    for name, (config, target, _) in choices.items():
        score = scores(config, views, labels, words, nreg)
        if name == 'ACC_RBF':
            for i, uid in enumerate(USERS):
                with np.load(OUT / f'owner{uid:02}_n24_scores_private.npz') as old:
                    np.testing.assert_allclose(score[:, i], old['ACC'], atol=1e-6, rtol=0)
        result[name] = evaluate(score, truth, ncal, target)
        print(name, policy[name], result[name]['10'], flush=True)
    # Transfer the frozen prototype to ACC and toggle enrollment weighting as
    # attribution controls. Neither control changes candidate selection.
    config, target, _ = choices['tuned_prototype']
    controls = {'ACC_same_prototype': ('ACC', *config[1:]),
                'prototype_toggle_weight': (*config[:-1], .65 if config[-1] == 0 else 0.)}
    for name, control in controls.items():
        result[name] = evaluate(scores(control, views, labels, words, nreg), truth, ncal, target)
        print(name, result[name]['10'], flush=True)
    # Each rotation changes only the registration word for every query.
    for rotation in range(1, len(np.unique(words[:nreg]))):
        rotated = scores(BASE, views, labels, words, nreg, rotation=rotation)
        name = f'ACC_RBF_crossword_rotation_{rotation}'
        result[name] = evaluate(rotated, truth, ncal, .05)
        print(name, result[name]['10'], flush=True)
    replay.write(OUT / 'backend_k3_public.json', dict(policy=policy, results=result,
                 prototype_controls=controls, calibration_candidates=len(entries),
                 query_windows=len(truth) - ncal))


if __name__ == '__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        main()
