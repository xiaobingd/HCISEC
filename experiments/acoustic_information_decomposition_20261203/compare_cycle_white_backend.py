"""Compare ACC and CycleGAN features with matched whitened prototype scoring."""
import argparse
import json

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from threadpoolctl import threadpool_limits

import compare_pure_acc_sameword_scoring as pure
import cycle_training_protocol_controls as controls
import independent_original_vr_cycle as cycle
import optimize_cycle_joint_errors as joint
import optimize_strict_sameword_backend as backend
import replay_original_vr_cycle as replay


OUT = controls.OUT / 'matched_cycle_white_backend'
ARMS = ('ACC', 'direct', 'cycle')


def fit_cells(data, fit):
    # One deterministic window per training identity and word for identical whitening budgets.
    return np.array([fit[(data['user'][fit] == uid) & (data['word'][fit] == word)][0]
                     for uid in backend.USERS for word in np.unique(data['word'][fit])])


def extract(uid, data, fit, white_fit, used, raw, cache):
    own = fit[data['user'][fit] == uid]
    model = torch.load(cycle.OUT / f'owner{uid:02}_n24_private.pt', map_location='cpu', weights_only=True)
    g, f = cycle.GeneratorAccToAudio().eval(), cycle.GeneratorAudioToAcc().eval()
    assert model['owner'] == uid and model['steps'] == 24
    g.load_state_dict(model['G'])
    f.load_state_dict(model['F'])
    indices = np.unique(np.r_[own, white_fit])
    own_rows = np.searchsorted(indices, own)
    white_rows = np.searchsorted(indices, white_fit)
    with torch.inference_mode():
        encoded = cycle.encoding(g, f, cycle.scale(raw, own)[indices])
    result = {}
    for arm, values, cache_name in zip(ARMS[1:], encoded, ('input256', 'cycle256')):
        z = replay.unit(StandardScaler().fit(values[own_rows]).transform(values[white_rows]))
        base_width = cache['ACC'].shape[-1]
        feature = cache[cache_name][uid - 1, :, base_width:] * (np.sqrt(1.25) / .5)
        result[f'{arm}_fit'] = z
        result[f'{arm}_view'] = feature
    final = OUT / f'owner{uid:02}_fit_private.npz'
    pending = final.with_suffix('.pending.npz')
    np.savez_compressed(pending, **result, fit_ids=data['sample_id'][white_fit],
                        evaluation_ids=data['sample_id'][used])
    pending.replace(final)
    print('Completed training feature extraction for', uid, flush=True)


def score_owner(view, anchors, uid, vocabulary, enrollment, ids, words):
    margins = np.empty(len(ids))
    for j, word in enumerate(vocabulary):
        active = words[ids] == word
        prototype = replay.unit(view[enrollment[:, j, :3]].mean(1))
        if anchors is not None:
            prototype = replay.unit(prototype + anchors)
        sims = view[ids[active]] @ prototype.T
        rivals = np.arange(10) != (uid - 1)
        margins[active] = sims[:, uid - 1] - sims[:, rivals].max(axis=1)
    return margins


def compare(data, white_fit, fit, used, labels, words, vocab, enrollment, cal40, query, cache):
    cal80 = np.r_[cal40, enrollment[:, :, 3].ravel()]
    ids = np.r_[cal80, query]
    all_acc = replay.base_embeddings()
    base = cache['ACC'][0]
    np.testing.assert_allclose(all_acc[used], base, atol=1e-6, rtol=0)
    assert not np.intersect1d(used, fit).size
    keys = [(name, anchor) for name in (*ARMS, 'ACC_full_fit') for anchor in (False, True)]
    scores = {key: np.empty((len(ids), 10)) for key in keys}
    full_white, full_anchor, _ = pure.white_with_anchor(all_acc[fit], data['user'][fit], data['word'][fit], base)
    acc_white, acc_anchor, _ = pure.white_with_anchor(
        all_acc[white_fit], data['user'][white_fit], data['word'][white_fit], base)
    for uid in backend.USERS:
        with np.load(OUT / f'owner{uid:02}_fit_private.npz') as saved:
            np.testing.assert_array_equal(saved['fit_ids'], data['sample_id'][white_fit])
            np.testing.assert_array_equal(saved['evaluation_ids'], data['sample_id'][used])
            variants = {'ACC': (acc_white, acc_anchor), 'ACC_full_fit': (full_white, full_anchor)}
            for arm in ARMS[1:]:
                train = np.column_stack((all_acc[white_fit], .5 * saved[f'{arm}_fit'])) / np.sqrt(1.25)
                view = np.column_stack((base, .5 * saved[f'{arm}_view'])) / np.sqrt(1.25)
                white, anchor, _ = pure.white_with_anchor(train, data['user'][white_fit], data['word'][white_fit], view)
                variants[arm] = white, anchor
        for name, enabled in keys:
            view, anchor = variants[name]
            scores[name, enabled][:, uid - 1] = score_owner(
                view, anchor if enabled else None, uid, vocab, enrollment, ids, words)
    truth = labels[ids, None] == backend.USERS
    result = {}
    for ncal in (len(cal40), len(cal80)):
        result[str(ncal)] = {}
        for (name, enabled), s in scores.items():
            tag = name + ('_anchor' if enabled else '')
            accepted = backend.decision(s[:ncal], s[len(cal80):], truth[:ncal], .05)
            result[str(ncal)][tag] = joint.metrics(s[len(cal80):], accepted, truth[len(cal80):])
            row = result[str(ncal)][tag]
            print(ncal, tag, row['macro'], row['counts'], flush=True)
    archived = json.loads((pure.OUT / 'summary_public.json').read_text(encoding='utf8'))['results']
    for ncal, rows in result.items():
        for name, ref in [('ACC_full_fit', 'white_margin'), ('ACC_full_fit_anchor', 'white_anchor_margin')]:
            assert rows[name]['counts'] == archived[ncal][ref]['counts']
    replay.write(OUT / 'summary_public.json', dict(results=result, fit_windows=len(white_fit),
                 acc_reference_fit_windows=len(fit), registration_per_user_word=3, query_windows=len(query)))


def main(owners, aggregate):
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as source:
        d = {name: source[name] for name in ('user', 'word', 'role', 'sample_id')}
    used, *schedule = controls.protocol(d)
    fit = replay.split(d)['fit']
    white_fit = fit_cells(d, fit)
    with np.load(controls.BASELINE / 'backend_views_private.npz') as saved:
        np.testing.assert_array_equal(saved['sample_id'], d['sample_id'][used])
        cache = {name: saved[name] for name in ('ACC', 'input256', 'cycle256')}
    pending = [u for u in owners if not (OUT / f'owner{u:02}_fit_private.npz').exists()]
    if pending:
        with np.load(cycle.OUT / 'frontend_private.npz') as frontend:
            np.testing.assert_array_equal(frontend['sample_id'], d['sample_id'])
            raw = torch.from_numpy(frontend['acc'])
        for uid in pending:
            extract(uid, d, fit, white_fit, used, raw, cache)
    if aggregate:
        compare(d, white_fit, fit, used, *schedule, cache)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owners', type=int, nargs='*', choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        main(args.owners, not args.extract_only)
