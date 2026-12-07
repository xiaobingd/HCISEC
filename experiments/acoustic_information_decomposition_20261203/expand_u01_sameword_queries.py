"""Evaluate one target across all ten existing same-word evaluation prompts."""
import argparse
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from threadpoolctl import threadpool_limits

import compare_cycle_white_backend as matched
import finetune_cycle_registration as registration


def main(diagnostics=False, exclude_query_words=(), owner=1, checkpoint_steps=None, adapt_registration=False):
    replay = matched.replay
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as source:
        data = {key: source[key] for key in ('sample_id', 'user', 'word', 'role')}
    fit = replay.split(data)['fit']
    white_fit = matched.fit_cells(data, fit)
    users, words, sample_ids = (data[key] for key in ('user', 'word', 'sample_id'))
    id_fields = np.array([tuple(map(int, sample_id.split('_'))) for sample_id in sample_ids])
    np.testing.assert_array_equal(id_fields[:, :2], np.column_stack((users, words)))
    repeats = id_fields[:, 2]
    vocab = np.arange(20, 30)
    if not set(exclude_query_words).issubset(vocab) or len(set(exclude_query_words)) == len(vocab):
        raise ValueError('Select fewer than ten query word IDs from 20 through 29')
    cells = np.array([[sorted(np.flatnonzero((users == uid) & (words == word)),
                              key=lambda i: sample_ids[i]) for word in vocab]
                      for uid in matched.backend.USERS])
    assert cells.shape == (10, 10, 8)
    assert len(np.unique(sample_ids)) == len(sample_ids)
    np.testing.assert_array_equal(repeats[cells], np.broadcast_to(np.arange(8), cells.shape))
    np.testing.assert_array_equal(words[cells], np.broadcast_to(vocab[None, :, None], cells.shape))
    np.testing.assert_array_equal(users[cells], np.broadcast_to(matched.backend.USERS[:, None, None], cells.shape))
    assert np.all(data['role'][cells] == 'held')
    assert not np.isin(words[fit], vocab).any()
    enroll = cells[:, :, :3]
    cal = cells[:, :, 3:5].ravel()
    query = cells[:, :, 5:].ravel()
    roles = np.r_[fit, enroll.ravel(), cal, query]
    assert len(np.unique(roles)) == len(roles)
    old_cal = words[cal] < 24
    assert old_cal.sum() == 80 and (words[query] >= 24).sum() == 180

    own = fit[users[fit] == owner]
    indices = np.unique(np.r_[own, white_fit, enroll.ravel(), cal, query])
    own_rows = np.searchsorted(indices, own)
    acc = replay.base_embeddings()
    fit_args = users[white_fit], words[white_fit]
    variants = {'ACC': matched.pure.white_with_anchor(acc[white_fit], *fit_args, acc)[0]}
    with np.load(matched.cycle.OUT / 'frontend_private.npz') as front:
        np.testing.assert_array_equal(front['sample_id'], sample_ids)
        signal = torch.from_numpy(front['acc'])
    full = matched.controls.OUT / f'p0/owner{owner:02}_full_private.pt'
    paths = {'full': full} if full.is_file() and checkpoint_steps is None else {}
    model_steps = {'full': 4550} if paths else {}
    adaptation = None
    if adapt_registration:
        if checkpoint_steps is not None or not full.is_file():
            raise ValueError('Registration adaptation requires the 4,550-step personal model')
        owner_enroll = enroll[np.flatnonzero(matched.backend.USERS == owner).item()].ravel()
        assert not np.intersect1d(owner_enroll, np.r_[cal, query]).size
        np.testing.assert_array_equal(np.unique(words[owner_enroll]), vocab)
        paths = {'registration_adapted': full}
        model_steps = {'registration_adapted': 4550}
        adaptation = dict(windows=len(owner_enroll), steps=registration.STEPS, batch=registration.BATCH,
                          words=vocab.tolist(), query_word_overlap=len(vocab), query_record_overlap=0,
                          calibration_record_overlap=0, loss='paired L1 plus cycle consistency L1')
    if checkpoint_steps is not None:
        tag = f'step{checkpoint_steps}'
        paths[tag] = full.with_name(f'owner{owner:02}_{tag}_private.pt')
        model_steps[tag] = checkpoint_steps
    if checkpoint_steps is None and (not diagnostics or not paths):
        paths['pilot'] = matched.cycle.OUT / f'owner{owner:02}_n24_private.pt'
        model_steps['pilot'] = 24
    for budget, path in paths.items():
        model = torch.load(path, map_location='cpu', weights_only=True)
        assert model['owner'] == owner and model['steps'] == model_steps[budget]
        g, f = matched.cycle.GeneratorAccToAudio().eval(), matched.cycle.GeneratorAudioToAcc().eval()
        g.load_state_dict(model['G'])
        f.load_state_dict(model['F'])
        if adapt_registration:
            registration.finetune(g, f, matched.cycle.scale(signal, own)[owner_enroll],
                                  owner_enroll, own, sample_ids, owner)
            adapted = full.with_name(f'owner{owner:02}_registration_adapted_private.pt')
            replay.save(adapted, dict(owner=owner, pretrained_steps=model['steps'],
                                      registration_steps=registration.STEPS,
                                      G=g.state_dict(), F=f.state_dict()))
        with torch.inference_mode():
            branches = matched.cycle.encoding(g, f, matched.cycle.scale(signal, own)[indices])
        for arm, features in zip(('direct', 'cycle'), branches):
            features = replay.unit(StandardScaler().fit(features[own_rows]).transform(features))
            combined = np.column_stack((acc[indices], .5 * features)) / np.sqrt(1.25)
            train = combined[np.searchsorted(indices, white_fit)]
            variants[f'{budget}_{arm}'] = matched.pure.white_with_anchor(train, *fit_args, combined)[0]
        print('Encoded', budget, flush=True)

    results = {}
    negative_cal = users[cal] != owner
    truth = users[query] == owner
    for word in vocab:
        assert (words[cal] == word).sum() == 20
        assert (words[query] == word).sum() == 30
        assert ((words[query] == word) & truth).sum() == 3
    for name, view in variants.items():
        align = (lambda x: x) if name == 'ACC' else lambda x: np.searchsorted(indices, x)
        view_words = words if name == 'ACC' else words[indices]
        score = matched.score_owner(view, None, owner, vocab, align(enroll), align(np.r_[cal, query]), view_words)
        cal_scores, query_scores = np.split(score, [len(cal)])
        results[name] = {}
        for rule, mask in [('original_80', old_cal), ('expanded_200', np.ones(len(cal), dtype=bool))]:
            cut = np.nextafter(np.quantile(cal_scores[negative_cal & mask], .95, method='higher'), np.inf)
            metrics = {}
            for pool, subset in [('original', words[query] < 24), ('additional', words[query] >= 24),
                                 ('combined', np.ones(len(query), dtype=bool))]:
                metrics[pool] = replay.metrics(query_scores[subset], truth[subset], cut)
            if exclude_query_words:
                keep = ~np.isin(words[query], exclude_query_words)
                metrics['retained'] = replay.metrics(query_scores[keep], truth[keep], cut)
            if diagnostics:
                metrics['per_word'] = {}
                for word in vocab:
                    subset = words[query] == word
                    s, y = query_scores[subset], truth[subset]
                    metrics['per_word'][str(word)] = {
                        'false_reject': int((s[y] < cut).sum()),
                        'false_accept': int((s[~y] >= cut).sum()),
                        'eer': replay.metrics(s, y, cut)['eer'],
                        'genuine_below_best_impostor': int((s[y] <= s[~y].max()).sum()),
                    }
            results[name][rule] = metrics
            print(name, rule, [(key, round(v['far'] * 100, 2), round(v['frr'] * 100, 2),
                                round(v['eer'] * 100, 2)) for key, v in metrics.items() if key != 'per_word'], flush=True)
    prefix = f'u{owner:02}'
    if checkpoint_steps is not None:
        prefix += f'_step{checkpoint_steps}'
    if adapt_registration:
        prefix += '_registration_adapted'
    filename = f'{prefix}_expanded_queries_diagnostics_public.json' if diagnostics else f'{prefix}_expanded_queries_public.json'
    if exclude_query_words:
        filename = f'{prefix}_query_word_sensitivity_' + '_'.join(map(str, sorted(set(exclude_query_words)))) + '_public.json'
    report = dict(
        results=results, owner=owner, model_steps=model_steps,
        threshold=f'U{owner:02} impostor Q95', calibration_windows=[80, 200],
        per_word_registration=3, query_windows=300, fit_windows=len(white_fit),
        excluded_query_word_ids=sorted(set(exclude_query_words)),
        split_audit=dict(training_word_overlap=0, role_index_overlap=0, same_word_prototypes=True,
                         enrollment_repetitions=[1, 2, 3], calibration_repetitions=[4, 5],
                         query_repetitions=[6, 7, 8], users_per_word=10, word_ids=vocab.tolist()))
    if adaptation is not None:
        report['registration_adaptation'] = adaptation
    replay.write(matched.OUT / filename, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', action='store_true')
    parser.add_argument('--owner', type=int, choices=range(1, 11), default=1)
    parser.add_argument('--exclude-query-word', type=int, action='append', default=[])
    parser.add_argument('--checkpoint-steps', type=int)
    parser.add_argument('--adapt-registration', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        main(args.diagnostics, args.exclude_query_word, args.owner, args.checkpoint_steps,
             args.adapt_registration)
