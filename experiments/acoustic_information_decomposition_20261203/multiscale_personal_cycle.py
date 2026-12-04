"""Adapt legacy personal CycleGANs with lightweight spectrogram residual blocks."""
import argparse
import json

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import independent_original_vr_cycle as original
import optimize_strict_sameword_backend as backend
import replay_original_vr_cycle as replay


OUT = replay.ROOT / 'outputs/vr_independent_multiscale_cycle'
ARMS = {
    'isotropic': ((3, 3), (3, 3), (3, 3)),
    'multiscale': ((3, 3), (1, 9), (9, 1)),
}
PROTOTYPE = ('cycle256', 'prototype', 1., None, 0.)


class SpectrogramResidual(nn.Module):
    def __init__(self, channels, kernels, width=48):
        super().__init__()
        self.reduce = nn.Conv2d(channels, width, 1, bias=False)
        self.branches = nn.ModuleList(nn.Conv2d(width // 3, width // 3, kernel,
                                               padding='same', groups=width // 3, bias=False)
                                      for kernel in kernels)
        self.expand = nn.Conv2d(width, channels, 1, bias=False)
        nn.init.zeros_(self.expand.weight)

    def forward(self, x):
        reduced = F.gelu(self.reduce(x)).chunk(3, dim=1)
        return x + self.expand(torch.cat([F.gelu(layer(h)) for layer, h in zip(self.branches, reduced)], dim=1))


def add_adapter(generator, kernels):
    generator.requires_grad_(False).eval()
    layers = list(generator.model)
    index = next(i for i, layer in enumerate(layers) if isinstance(layer, nn.ConvTranspose2d))
    adapter = SpectrogramResidual(layers[index].in_channels, kernels)
    generator.model.insert(index, adapter)
    return adapter


def adapt(g, f, a, b, train, steps):
    params = [p for model in (g, f) for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=3e-4)
    for ids in train[:2 * steps].reshape(steps, 2):
        x, y = a[ids], b[ids]
        ga, fb = g(x), f(y)
        pair = F.l1_loss(ga, y) + F.l1_loss(fb, x)
        cycle = F.l1_loss(f(ga), x) + F.l1_loss(g(fb), y)
        optimizer.zero_grad()
        (pair + cycle).backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()


@torch.no_grad()
def diagnostics(g, f, x, y):
    ga, fb = g(x), f(y)
    return dict(audio_l1=F.l1_loss(ga, y).item(), acc_l1=F.l1_loss(fb, x).item(),
                acc_cycle_l1=F.l1_loss(f(ga), x).item(), audio_cycle_l1=F.l1_loss(g(fb), y).item())


def enroll_scores(view, label, word, nreg, uid):
    result = []
    for w in np.unique(word[:nreg]):
        reg = np.flatnonzero(word[:nreg] == w)
        query = np.flatnonzero(word[nreg:] == w)
        ids = label[reg]
        value = backend.score_word(view[reg], ids == uid, ids, view[nreg + query], PROTOTYPE)
        result.append((query, value))
    out = np.empty(len(label) - nreg)
    for query, value in result:
        out[query] = value
    return out


def owner(uid, a, b, d, ix, used, base, steps):
    nreg = len(ix['reg'])
    labels, words = d['user'][used], d['word'][used]
    fit = ix['fit'][d['user'][ix['fit']] == uid]
    # The original 24-step run consumed the first 48 entries of this permutation.
    history = np.random.default_rng(42 + uid).permutation(fit)
    training, diagnostic = history[:48], history[-12:]
    assert not np.intersect1d(training, diagnostic).size
    a, b = original.scale(a, fit), original.scale(b, fit)
    ckpt = torch.load(original.OUT / f'owner{uid:02}_n24_private.pt', weights_only=True)
    assert ckpt['owner'] == uid and ckpt['steps'] == 24
    g = original.GeneratorAccToAudio().eval()
    f = original.GeneratorAudioToAcc().eval()
    g.load_state_dict(ckpt['G'])
    f.load_state_dict(ckpt['F'])
    with np.load(original.OUT / 'backend_views_private.npz') as old:
        np.testing.assert_array_equal(old['sample_id'], d['sample_id'][used])
        frozen = old['cycle256'][uid - 1]
    scores = {'original': enroll_scores(frozen, labels, words, nreg, uid)}
    checks = {'original': diagnostics(g, f, a[diagnostic], b[diagnostic])}
    for arm, kernels in ARMS.items():
        torch.manual_seed(4100 + uid)
        blocks = [add_adapter(model, kernels) for model in (g, f)]
        adapt(g, f, a, b, training, steps)
        checks[arm] = diagnostics(g, f, a[diagnostic], b[diagnostic])
        checks[arm]['adapter_parameters'] = sum(p.numel() for block in blocks for p in block.parameters())
        _, profile = original.encoding(g, f, a[np.r_[fit, used]])
        fit_scaler = StandardScaler().fit(profile[:len(fit)])
        z = replay.unit(fit_scaler.transform(profile[len(fit):]))
        view = np.column_stack((base, .5 * z)) / np.sqrt(1.25)
        scores[arm] = enroll_scores(view, labels, words, nreg, uid)
        for model, block in zip((g, f), blocks):
            del model.model[list(model.model).index(block)]
        print('owner', uid, arm, checks[arm], flush=True)
    np.savez_compressed(OUT / f'owner{uid:02}_s{steps}_private.npz', **scores,
                        sample_id=d['sample_id'][used[nreg:]])
    replay.write(OUT / f'owner{uid:02}_s{steps}_diagnostics_public.json', checks)


def run(args):
    OUT.mkdir(exist_ok=True)
    d, ix, a, b = original.prepare()
    used = np.r_[ix['reg'], ix['cal'], ix['sameword']]
    nreg, ncal = len(ix['reg']), len(ix['cal'])
    with np.load(original.OUT / 'backend_views_private.npz') as old:
        np.testing.assert_array_equal(old['sample_id'], d['sample_id'][used])
        base = old['ACC'][0]
    for uid in args.owners:
        prefix = OUT / f'owner{uid:02}_s{args.steps}'
        if not all(prefix.with_name(prefix.name + suffix).is_file()
                   for suffix in ('_diagnostics_public.json', '_private.npz')):
            owner(uid, a, b, d, ix, used, base, args.steps)
    matrix = {name: [] for name in ('original', *ARMS)}
    by_user = {}
    for uid in backend.USERS:
        path = OUT / f'owner{uid:02}_s{args.steps}_diagnostics_public.json'
        if not path.exists():
            return
        by_user[int(uid)] = json.loads(path.read_text(encoding='utf8'))
        with np.load(OUT / f'owner{uid:02}_s{args.steps}_private.npz') as saved:
            np.testing.assert_array_equal(saved['sample_id'], d['sample_id'][used[nreg:]])
            for arm in matrix:
                matrix[arm].append(saved[arm])
    y = d['user'][used[nreg:], None] == backend.USERS
    results = {arm: backend.evaluate(np.stack(rows, axis=1), y, ncal, .03) for arm, rows in matrix.items()}
    replay.write(OUT / f's{args.steps}_public.json', dict(steps=args.steps, results=results,
                 generation_diagnostics=by_user))
    for arm, metrics in results.items():
        print(arm, metrics['10'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owners', nargs='+', type=int, choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument('--steps', type=int, choices=range(1, 25), default=6)
    parser.add_argument('--threads', type=int, default=4)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    with threadpool_limits(options.threads):
        run(options)
