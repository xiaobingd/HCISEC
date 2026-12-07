"""Select same-word score fusion using registration takes held out from every encoder."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import run_all40_mei_identity_cycle as mei


base = mei.base
OUT = base.OUT / 'score_fusion_crossfit'
WEIGHTS = (0., .10, .25, .50, 1.)
MODALITIES = ('raw', 'cycle')


@torch.inference_mode()
def cycle_stats(path, owner, holdout, x):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    assert (checkpoint['owner'], checkpoint['method'], checkpoint['steps']) == (owner, 'mei_repeat', mei.STEPS)
    assert checkpoint.get('holdout_take') == holdout
    g, f = mei.Generator(3, 1).eval(), mei.Generator(1, 3).eval()
    g.load_state_dict(checkpoint['G'])
    f.load_state_dict(checkpoint['F'])
    return torch.cat([mei.cycle_statistics(f(g(batch))) for batch in x.split(32)]).numpy()


def score_fold(owner, ids, users, words, raw, enroll, evaluation, checkpoint, holdout):
    assert not np.intersect1d(enroll, evaluation).size
    folder = OUT if holdout is None else OUT / f'fold{holdout}'
    folder.mkdir(parents=True, exist_ok=True)
    acc = base.train_acc(ids, users, enroll, base.OUT if holdout is None else folder)
    white_fit = enroll[:, :, 0].ravel()
    own = enroll[owner - 1].ravel()
    used = np.unique(np.r_[enroll.ravel(), evaluation])
    x = mei.acc_scale(raw[used], raw[own])
    enroll_rows = np.searchsorted(used, enroll)
    evaluation_rows = np.searchsorted(used, evaluation)
    white_rows = np.searchsorted(used, white_fit)
    own_rows = np.searchsorted(used, own)
    features = dict(acc=acc[used], raw=mei.cycle_statistics(x).numpy(),
                    cycle=cycle_stats(checkpoint, owner, holdout, x))
    scores = {}
    for name, z in features.items():
        if name != 'acc':
            z = base.replay.unit(StandardScaler().fit(z[own_rows]).transform(z))
        view = base.matched.pure.white_with_anchor(z[white_rows], users[white_fit], words[white_fit], z)[0]
        scores[name] = base.matched.score_owner(view, None, owner, base.WORDS, enroll_rows,
                                                evaluation_rows, words[used])
    return scores


def threshold(scores, genuine):
    return np.nextafter(np.quantile(scores[~genuine], .95, method='higher'), np.inf)


def choose(folds, modality):
    trials = []
    for weight in WEIGHTS:
        values = []
        for scores, genuine in folds:
            s = scores['acc'] + weight * scores[modality]
            values.append(base.replay.metrics(s, genuine, threshold(s, genuine)))
        trials.append(dict(weight=weight, frr=float(np.mean([v['frr'] for v in values])),
                           far=float(np.mean([v['far'] for v in values])),
                           fold_frr=[v['frr'] for v in values]))
    initial = np.round(trials[0]['fold_frr'], 12)
    eligible = [v for v in trials if (np.round(v['fold_frr'], 12) <= initial).sum() >= 2]
    return min(eligible, key=lambda v: (round(v['frr'], 12), v['weight']))['weight'], trials


def run(owner, final_dir):
    ids, users, words, enroll, calibration, query = base.protocol()
    raw = mei.three_axis_acc(ids)
    folds = []
    for take in (1, 2, 3):
        held = enroll[:, :, take - 1].ravel()
        registration = np.delete(enroll, take - 1, axis=2)
        assert not np.intersect1d(registration, np.r_[held, calibration, query]).size
        path = OUT / f'fold{take}/u{owner:02}_mei_repeat_private.pt'
        folds.append((score_fold(owner, ids, users, words, raw, registration, held, path, take),
                      users[held] == owner))
        print(f'U{owner:02} fold {take} complete', flush=True)
    selection = {name: choose(folds, name) for name in MODALITIES}
    locked = {name: dict(weight=weight, candidates=rows) for name, (weight, rows) in selection.items()}
    base.replay.write(OUT / f'u{owner:02}_weights_public.json', locked)

    path = final_dir / f'u{owner:02}_mei_repeat_private.pt'
    scores = score_fold(owner, ids, users, words, raw, enroll, np.r_[calibration, query], path, None)
    cal_truth, query_truth = users[calibration] == owner, users[query] == owner
    results = {}
    comparisons = [('acc', scores['acc'])]
    for name, (weight, _) in selection.items():
        comparisons.extend(((name, scores['acc'] + weight * scores[name]),
                            (f'{name}_fixed025', scores['acc'] + .25 * scores[name])))
    for name, s in comparisons:
        cal, test = np.split(s, [len(calibration)])
        cut = threshold(cal, cal_truth)
        current_errors = (test >= cut) != query_truth
        results[name] = base.replay.metrics(test, query_truth, cut)
        if name == 'acc':
            acc_errors = current_errors
        else:
            results[name].update(
                corrected_rejects=int((query_truth & acc_errors & ~current_errors).sum()),
                new_rejects=int((query_truth & ~acc_errors & current_errors).sum()),
                corrected_accepts=int((~query_truth & acc_errors & ~current_errors).sum()),
                new_accepts=int((~query_truth & ~acc_errors & current_errors).sum()))
    record = dict(owner=owner, words=40, folds=3, fold_training_takes=2, query_takes=[6, 7, 8],
                  calibration_takes=[4, 5], selection=locked, results=results)
    base.replay.write(OUT / f'u{owner:02}_fusion_public.json', record)
    print(f'U{owner:02} final results {results}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True, type=int, choices=(2, 3))
    parser.add_argument('--final-dir', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(3):
        run(args.owner, args.final_dir)
