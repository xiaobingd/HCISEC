"""Test early frequency-preserving readouts from frozen personal CycleGANs."""
import argparse
import itertools

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from threadpoolctl import threadpool_limits

import independent_original_vr_cycle as original
import optimize_strict_sameword_backend as backend
import replay_original_vr_cycle as replay


OUT = replay.ROOT / 'outputs/vr_independent_early_cycle_readout'
VIEWS = tuple(f'{domain}_{layer}_{pool}' for domain, layer, pool in itertools.product(
    ('direct', 'cycle'), ('pre', 'down1', 'down2'), ('global', 'bands')))


@torch.inference_mode()
def early_features(model, x):
    parts = {f'{layer}_{pool}': [] for layer, pool in itertools.product(
        ('pre', 'down1', 'down2'), ('global', 'bands'))}
    for batch in x.split(32):
        for name, layer in zip(('pre', 'down1', 'down2'), (model[:4], model[4:7], model[7:10])):
            batch = layer(batch)
            sections = batch.tensor_split(4, dim=2)
            global_stats = torch.cat((batch.mean((2, 3)), batch.std((2, 3), unbiased=False)), dim=1)
            band_stats = torch.cat([stat for band in sections for stat in (
                band.mean((2, 3)), band.std((2, 3), unbiased=False))], dim=1)
            parts[f'{name}_global'].append(global_stats)
            parts[f'{name}_bands'].append(band_stats)
    return {name: torch.cat(rows).numpy() for name, rows in parts.items()}


@torch.inference_mode()
def extract(uid, raw, d, ix, used):
    fit = ix['fit'][d['user'][ix['fit']] == uid]
    c = torch.load(original.OUT / f'owner{uid:02}_n24_private.pt', weights_only=True, map_location='cpu')
    assert c['owner'] == uid and c['steps'] == 24
    g, f = original.GeneratorAccToAudio().eval(), original.GeneratorAudioToAcc().eval()
    g.load_state_dict(c['G'])
    f.load_state_dict(c['F'])
    # Fit all early readout normalizers on the same owner-specific fit data as the legacy readout.
    x = original.scale(raw, fit)[np.r_[fit, used]]
    xr = torch.cat([f(g(batch)) for batch in x.split(16)])
    features = {}
    for domain, signal in (('direct', x), ('cycle', xr)):
        for layer, values in early_features(g.model, signal).items():
            scaler = StandardScaler().fit(values[:len(fit)])
            features[f'{domain}_{layer}'] = replay.unit(scaler.transform(values[len(fit):]))
    np.savez_compressed(OUT / f'owner{uid:02}_early_private.npz', **features,
                        sample_id=d['sample_id'][used])
    print('Extracted owner', uid, flush=True)


def feature_views(used, sample_id):
    with np.load(original.OUT / 'backend_views_private.npz') as old:
        np.testing.assert_array_equal(old['sample_id'], sample_id[used])
        views = {name: old[name] for name in ('ACC', 'cycle256')}
    early = {name: [] for name in VIEWS}
    for uid in backend.USERS:
        with np.load(OUT / f'owner{uid:02}_early_private.npz') as saved:
            np.testing.assert_array_equal(saved['sample_id'], sample_id[used])
            for name in early:
                early[name].append(saved[name])
    views.update({name: np.stack(rows) for name, rows in early.items()})
    return views


def run_scores(views, labels, words, nreg, config):
    early, mode, weight = config
    background = views['cycle256'] if mode == 'skip' else views['ACC']
    v = background if early is None else np.concatenate((background, weight * views[early]), axis=2)
    # Cosine uses normalized prototypes, so the common concatenation scale cancels.
    return backend.scores((mode, 'prototype', 1., None, 0.), {mode: v}, labels, words, nreg)


def evaluate_all(d, ix, used):
    nreg, ncal = len(ix['reg']), len(ix['cal'])
    labels, words = d['user'][used], d['word'][used]
    y = labels[nreg:, None] == backend.USERS
    view = feature_views(used, d['sample_id'])
    last_cal = nreg + ncal
    development = ({name: array[:, :last_cal] for name, array in view.items()},
                   labels[:last_cal], words[:last_cal], nreg)
    base = (None, 'skip', 0.)
    base_dev = backend.cross_validate(run_scores(*development, base), y[:ncal], words[nreg:last_cal], (.03,))[0]
    candidates = []
    for c in itertools.product(VIEWS, ('skip', 'replace'), (.25, .5, 1.)):
        score = run_scores(*development, c)
        for target, error in zip((.03, .04, .05), backend.cross_validate(
                score, y[:ncal], words[nreg:last_cal], (.03, .04, .05))):
            candidates.append((c, target, error))

    def select(domain, mode):
        eligible = (row for row in candidates if row[0][0].startswith(domain) and row[0][1] == mode)
        return min(eligible, key=lambda row: (-min((base_dev - row[2]) / [.005, .01]), row[2].mean()))

    choices = {'original': (base, .03, base_dev),
               'direct_skip': select('direct', 'skip'),
               'cycle_skip': select('cycle', 'skip'),
               'direct_replace': select('direct', 'replace'),
               'cycle_replace': select('cycle', 'replace')}
    policy = {name: dict(config=c, target=t, calibration_far_frr=e.tolist())
              for name, (c, t, e) in choices.items()}
    replay.write(OUT / 'frozen_policy_public.json', policy)
    _, target, _ = choices['cycle_skip']
    c = choices['cycle_skip'][0]
    matched = ('direct_' + c[0].removeprefix('cycle_'), *c[1:])
    choices['matched_direct_for_cycle_skip'] = (matched, target, None)
    results = {}
    for name, (config, target, _) in choices.items():
        score = run_scores(view, labels, words, nreg, config)
        results[name] = backend.evaluate(score, y, ncal, target)
        print(name, config, target, results[name]['10'], flush=True)
    replay.write(OUT / 'summary_public.json', dict(policy=policy, results=results,
                 matched_direct_control=matched, calibration_candidates=len(candidates)))


def run(args):
    OUT.mkdir(exist_ok=True)
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as raw:
        d = {key: raw[key] for key in ('user', 'word', 'role', 'sample_id')}
    ix = replay.split(d)
    used = np.r_[ix['reg'], ix['cal'], ix['sameword']]
    assert len(np.unique(d['sample_id'][used])) == len(used)
    pending = [u for u in args.owners if not (OUT / f'owner{u:02}_early_private.npz').exists()]
    if pending:
        with np.load(original.OUT / 'frontend_private.npz') as frontend:
            np.testing.assert_array_equal(frontend['sample_id'], d['sample_id'])
            raw = torch.from_numpy(frontend['acc'])
        for uid in pending:
            extract(uid, raw, d, ix, used)
    if all((OUT / f'owner{u:02}_early_private.npz').exists() for u in backend.USERS):
        evaluate_all(d, ix, used)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owners', nargs='+', type=int, choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        run(args)
