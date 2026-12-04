"""Compare matched identity adaptation with and without cycle losses for U01."""
import json

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import cycle_training_protocol_controls as controls
import independent_original_vr_cycle as original
import replay_original_vr_cycle as replay
import train_full_independent_cycle as full


OUT = controls.OUT / 'u01_identity_margin'
STEPS = 12
MARGIN = .2


def encoder(g):
    return g.model[:next(i for i, layer in enumerate(g.model) if isinstance(layer, nn.ConvTranspose2d))]


def embedding(enc, x):
    h = enc(x)
    return torch.cat((h.mean((2, 3)), h.std((2, 3), unbiased=False)), dim=1)


def training_batches(d, fit):
    rng = np.random.default_rng(4301)
    words = d['word'][fit]
    user = d['user'][fit]
    order = rng.permutation(np.unique(words))[:STEPS]
    assert len(order) == STEPS
    for word in order:
        own = fit[(words == word) & (user == 1)]
        others = np.unique(user[(words == word) & (user != 1)])
        anchor, genuine = rng.choice(own, 2, replace=False)
        impostors = [rng.choice(fit[(words == word) & (user == u)])
                     for u in rng.choice(others, 2, replace=False)]
        yield np.array([anchor, genuine, *impostors])


def build(initial):
    g, f = original.GeneratorAccToAudio().eval(), original.GeneratorAudioToAcc().eval()
    for name, net in [('G', g), ('F', f)]:
        net.load_state_dict(initial[name])
        net.requires_grad_(False)
    enc = encoder(g)
    enc[-1].requires_grad_(True)
    return g, f, enc


def adapt(g, f, enc, x, y, batches, cycle_weight):
    params = list(enc[-1].parameters())
    optimizer = torch.optim.Adam(params, lr=1e-4)
    trace = []
    for ids in batches:
        sample = x[ids]
        z = F.normalize(embedding(enc, sample), dim=1)
        positive = z[0] @ z[1]
        negative = (z[2:] @ z[0]).max()
        identity = F.relu(MARGIN + negative - positive)
        own, audio = sample[:2], y[ids[:2]]
        generated = g(own)
        paired = F.l1_loss(generated, audio)
        with torch.no_grad():
            fake_acc = f(audio)
        cycle = F.l1_loss(f(generated), own) + F.l1_loss(g(fake_acc), audio)
        loss = identity + paired + cycle_weight * cycle
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        trace.append([float(v.detach()) for v in (identity, paired, cycle, positive - negative, norm)])
    return trace


@torch.inference_mode()
def profiles(g, f, x, own, used, base):
    direct, cycle = original.encoding(g, f, x[np.r_[own, used]])
    result = {}
    for name, profile in [('direct', direct), ('cycle', cycle)]:
        z = replay.unit(StandardScaler().fit(profile[:len(own)]).transform(profile[len(own):]))
        result[name] = np.column_stack((base, .5 * z)) / np.sqrt(1.25)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = full.OUT / 'owner01_full_private.pt'
    if path.exists():
        ck = torch.load(path, map_location='cpu', weights_only=True)
        initial, step = ck, int(ck['steps'])
    else:
        ck = torch.load(full.OUT / 'owner01_training_private.pt', map_location='cpu', weights_only=False)
        assert ck['protocol'][0] == 1
        initial, step = {name: ck['models'][name] for name in ('G', 'F')}, int(ck['step'])
    d, ix, x, y = original.prepare()
    used, users, words, vocab, enroll, cal, query = controls.protocol(d)
    assert not np.isin(ix['fit'], used).any()
    own = ix['fit'][d['user'][ix['fit']] == 1]
    x, y = original.scale(x, own), original.scale(y, own)
    batches = list(training_batches(d, ix['fit']))
    with np.load(controls.BASELINE / 'backend_views_private.npz') as cached:
        np.testing.assert_array_equal(cached['sample_id'], d['sample_id'][used])
        base = cached['ACC'][0]
    evaluation = np.r_[cal, query]
    truth = users[evaluation] == 1
    ncal = len(cal)
    metrics = {}

    def assess(name, view):
        scores = controls.score(view[None], users, vocab, enroll, evaluation, words,
                                3, 'per_word', (1,))[:, 0]
        cut = np.nextafter(np.quantile(scores[:ncal][~truth[:ncal]], .95, method='higher'), np.inf)
        s, target = scores[ncal:], truth[ncal:]
        qwords = words[query]
        margin = [float(np.mean(s[(qwords == w) & target]) - np.max(s[(qwords == w) & ~target]))
                  for w in vocab]
        metrics[name] = {**replay.metrics(s, target, cut),
                         'genuine_median_above_threshold': float(np.median(s[target] - cut)),
                         'impostor_q95_above_threshold': float(np.quantile(s[~target] - cut, .95)),
                         'mean_word_margin_to_hardest_impostor': float(np.mean(margin))}
        print(name, json.dumps(metrics[name]), flush=True)

    assess('ACC', base)
    trace = {}
    for arm, weight in [('frozen', None), ('identity_no_cycle', 0.), ('identity_cycle', 1.)]:
        g, f, enc = build(initial)
        if weight is not None:
            trace[arm] = adapt(g, f, enc, x, y, batches, weight)
            assert any(row[-1] > 0 for row in trace[arm])
        for kind, view in profiles(g, f, x, own, used, base).items():
            assess(f'{arm}_{kind}', view)
    training = {}
    for arm, rows in trace.items():
        values = np.array(rows)
        training[arm] = dict(active_batches=int((values[:, 0] > 0).sum()),
                             mean_identity_loss=float(values[:, 0].mean()),
                             mean_paired_l1=float(values[:, 1].mean()),
                             mean_cycle_l1=float(values[:, 2].mean()),
                             mean_cosine_margin=float(values[:, 3].mean()),
                             mean_gradient_norm=float(values[:, 4].mean()))
    replay.write(OUT / 'summary_public.json', dict(owner=1, initialization_step=step,
                 steps=STEPS, margin=MARGIN, threshold_rule='U01 calibration impostor q95',
                 metrics=metrics, training=training))


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()
