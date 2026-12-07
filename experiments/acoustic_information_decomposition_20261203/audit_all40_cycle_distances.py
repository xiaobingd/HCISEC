"""Audit 40-word repeat distances and score shifts using frozen Mei CycleGANs."""

import argparse

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import run_all40_mei_identity_cycle as mei


base = mei.base
OUT = mei.OUT / 'distance_audit'
MODELS = ('mei', 'mei_stats_fixed', 'mei_stats_adaptive')
COMPONENTS = dict(full=slice(None), shape=slice(0, 120), spread=slice(120, 240),
                  segments=slice(240, 720))


@torch.inference_mode()
def statistics(acc, owner, method):
    ckpt = torch.load(mei.OUT / f'u{owner:02}_{method}_private.pt', map_location='cpu', weights_only=True)
    assert (ckpt['owner'], ckpt['method'], ckpt['steps']) == (owner, method, mei.STEPS)
    g, f = mei.Generator(3, 1).eval(), mei.Generator(1, 3).eval()
    g.load_state_dict(ckpt['G'])
    f.load_state_dict(ckpt['F'])
    return torch.cat([mei.cycle_statistics(f(g(batch))) for batch in acc.split(32)]).numpy()


def distances(view, owner, enroll, query):
    j = owner - 1
    others = np.arange(len(base.USERS)) != j
    reference = view[enroll[j]]
    # Each comparison uses a query and an enrollment take of the same word.
    genuine = 1 - np.einsum('wqd,wrd->wqr', view[query[j]], reference)
    impostor = 1 - np.einsum('uwqd,wrd->uwqr', view[query[others]], reference)
    genuine = np.median(genuine, axis=(1, 2))
    # Nearest rival by the median of its nine query-enrollment distances.
    impostor = np.median(impostor, axis=(2, 3)).min(axis=0)
    gap = impostor - genuine
    return dict(genuine_distance=float(np.mean(genuine)), nearest_impostor_distance=float(np.mean(impostor)),
                gap=float(np.mean(gap)), words_positive_gap=int((gap > 0).sum()),
                per_word=[dict(word=w, genuine=float(genuine[w]), impostor=float(impostor[w]), gap=float(gap[w]))
                          for w in base.WORDS.tolist()])


def score_audit(values, owner, users, words, enroll, cal, query):
    white_fit = enroll[:, :, 0].ravel()
    view = base.matched.pure.white_with_anchor(values[white_fit], users[white_fit], words[white_fit], values)[0]
    scores = base.matched.score_owner(view, None, owner, base.WORDS, enroll, np.r_[cal, query], words)
    cal_scores, query_scores = np.split(scores, [len(cal)])
    cal_genuine = users[cal] == owner
    query_genuine = users[query] == owner
    cut = np.nextafter(np.quantile(cal_scores[~cal_genuine], .95, method='higher'), np.inf)
    result = base.replay.metrics(query_scores, query_genuine, cut)
    result.update(threshold=float(cut),
                  genuine_cal_median_above_cut=float(np.median(cal_scores[cal_genuine]) - cut),
                  genuine_query_median_above_cut=float(np.median(query_scores[query_genuine]) - cut),
                  genuine_query_q10_above_cut=float(np.quantile(query_scores[query_genuine], .1) - cut),
                  impostor_query_q95_above_cut=float(np.quantile(query_scores[~query_genuine], .95) - cut))
    return result


def audit(owner, methods):
    sample_ids, users, words, enroll, cal, query = base.protocol()
    query_cells = query.reshape(len(base.USERS), len(base.WORDS), 3)
    assert not np.intersect1d(enroll, query).size and not np.intersect1d(cal, query).size
    acc = base.train_acc(sample_ids, users, enroll)
    raw = mei.three_axis_acc(sample_ids)
    own = enroll[owner - 1].ravel()
    raw = mei.acc_scale(raw, raw[own])
    scores = {'acc': score_audit(acc, owner, users, words, enroll, cal, query)}
    geometry = {}
    for method in ('raw_stats', *methods):
        raw_stats = mei.cycle_statistics(raw).numpy() if method == 'raw_stats' else statistics(raw, owner, method)
        assert raw_stats.shape == (len(sample_ids), 720)
        stats = StandardScaler().fit(raw_stats[own]).transform(raw_stats)
        geometry[method] = {key: distances(base.replay.unit(stats[:, cols]), owner, enroll, query_cells)
                            for key, cols in COMPONENTS.items()}
        fused = np.column_stack((acc, .5 * base.replay.unit(stats))) / np.sqrt(1.25)
        scores[method] = score_audit(fused, owner, users, words, enroll, cal, query)
        print(f'U{owner:02} {method} geometry and locked-threshold evaluation complete', flush=True)
    out = dict(owner=owner, words=40, training_repetitions=[1, 2, 3], calibration_repetitions=[4, 5],
               query_repetitions=[6, 7, 8], geometry=geometry, scores=scores)
    base.replay.write(OUT / f'u{owner:02}_distance_audit_public.json', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True, type=int, choices=(1, 2, 3))
    parser.add_argument('--methods', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        audit(args.owner, args.methods)
