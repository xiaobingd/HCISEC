"""Change only the verifier on the current pure ACC same-word K3 trials."""
import numpy as np
from threadpoolctl import threadpool_limits

import cycle_training_protocol_controls as controls
import optimize_cycle_joint_errors as joint
import optimize_strict_sameword_backend as backend
import replay_original_vr_cycle as replay


OUT = controls.OUT / 'pure_acc_backend_attribution'


def prototype_scores(view, vocab, enrollment, evaluation, words, anchor=None):
    scores = np.empty((len(evaluation), 10))
    for j, word in enumerate(vocab):
        selected = words[evaluation] == word
        gallery = enrollment[:, j, :3]
        for i, vectors in enumerate(view):
            prototypes = replay.unit(vectors[gallery].mean(axis=1))
            if anchor is not None:
                prototypes = replay.unit(prototypes + anchor)
            scores[selected, i] = replay.unit(vectors[evaluation[selected]]) @ prototypes[i]
    return scores


def relative(scores):
    # Each claim is compared with the best of the other enrolled prototypes.
    rivals = np.broadcast_to(scores[:, None, :], (len(scores), 10, 10)).copy()
    rivals[:, np.arange(10), np.arange(10)] = -np.inf
    return scores - rivals.max(axis=-1)


def white_with_anchor(fit_vectors, fit_users, fit_words, vectors):
    vocabulary = np.unique(fit_words)
    means = np.array([[fit_vectors[(fit_users == uid) & (fit_words == word)].mean(0)
                       for word in vocabulary] for uid in backend.USERS])
    assert np.isfinite(means).all()
    residuals = (means - means.mean(1, keepdims=True)).reshape(-1, means.shape[-1])
    _, singular, axes = np.linalg.svd(residuals, full_matrices=False)
    average = (singular ** 2).sum() / means.shape[-1]
    correction = (1 / np.sqrt(1 + singular ** 2 / average) - 1)[:, None] * axes

    def transform(x):
        return replay.unit(x + (x @ axes.T) @ correction)

    white_means = np.array([[transform(fit_vectors[(fit_users == uid) & (fit_words == word)]).mean(0)
                             for word in vocabulary] for uid in backend.USERS])
    return transform(vectors), replay.unit(white_means.mean(1)), replay.unit(means.mean(1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as raw:
        data = {key: raw[key] for key in ('sample_id', 'user', 'word', 'role')}
    used, labels, words, vocab, enrollment, cal40, query = controls.protocol(data)
    cal80 = np.r_[cal40, enrollment[:, :, 3].ravel()]
    evaluation = np.r_[cal80, query]
    fit = replay.split(data)['fit']
    assert np.unique(evaluation).size == len(evaluation)
    assert not np.intersect1d(evaluation, enrollment[:, :, :3]).size
    assert not np.intersect1d(data['sample_id'][used[evaluation]], data['sample_id'][fit]).size
    with np.load(controls.BASELINE / 'backend_views_private.npz') as cache:
        np.testing.assert_array_equal(cache['sample_id'], data['sample_id'][used])
        view = cache['ACC']
    pure_cosine = prototype_scores(view, vocab, enrollment, evaluation, words)
    assert np.allclose(view, view[0], atol=1e-7)
    all_vectors = replay.base_embeddings()
    np.testing.assert_allclose(all_vectors[used], view[0], atol=1e-6, rtol=0)
    white, anchor, raw_anchor = white_with_anchor(all_vectors[fit], data['user'][fit], data['word'][fit], view[0])
    white = np.broadcast_to(white, view.shape)
    scores = dict(rbf=controls.score(view, labels, vocab, enrollment, evaluation, words, 3, 'per_word'),
                  rbf_k2=controls.score(view, labels, vocab, enrollment, evaluation, words, 2, 'per_word'),
                  cosine=pure_cosine, prototype_margin=relative(pure_cosine),
                  white_margin=relative(prototype_scores(white, vocab, enrollment, evaluation, words)),
                  anchor_margin=relative(prototype_scores(view, vocab, enrollment, evaluation, words, raw_anchor)),
                  white_anchor_margin=relative(prototype_scores(white, vocab, enrollment, evaluation, words, anchor)))
    truth = labels[evaluation, None] == backend.USERS
    result = {}
    for ncal in (len(cal40), len(cal80)):
        result[str(ncal)] = {}
        for name, s in scores.items():
            query_s, query_y = s[len(cal80):], truth[len(cal80):]
            accepted = backend.decision(s[:ncal], query_s, truth[:ncal], .05)
            row = joint.metrics(query_s, accepted, query_y)
            row['per_word'] = {int(w): dict(false_reject=int((~accepted[words[query] == w] &
                                                             query_y[words[query] == w]).sum()),
                                                false_accept=int((accepted[words[query] == w] &
                                                                  ~query_y[words[query] == w]).sum()))
                               for w in vocab}
            result[str(ncal)][name] = row
            print(ncal, name, row['macro'], row['counts'], row['per_word'], flush=True)
    replay.write(OUT / 'summary_public.json', dict(results=result, nominal_far=.05,
                 query_windows=len(query), enrollment_per_user_word=3))


if __name__ == '__main__':
    with threadpool_limits(2):
        main()
