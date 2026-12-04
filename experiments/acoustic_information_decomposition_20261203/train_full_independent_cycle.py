"""Run the complete independent CycleGAN schedule on the fixed VR fit set."""
import argparse
import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import cycle_training_protocol_controls as controls
import independent_original_vr_cycle as original
import optimize_strict_sameword_backend as backend
import replay_original_vr_cycle as replay
from sklearn.preprocessing import StandardScaler


OUT = controls.OUT / 'p0'
EPOCHS, BATCH, SEED = 350, 16, 42


def train_owner(uid, x, y, fit, device):
    path = OUT / f'owner{uid:02}_training_private.pt'
    done = OUT / f'owner{uid:02}_full_private.pt'
    if done.exists():
        path.unlink(missing_ok=True)
        return
    torch.manual_seed(SEED)
    x = original.scale(x, fit).to(device)
    y = original.scale(y, fit).to(device)
    nets = {name: model.to(device) for name, model in original.models().items()}
    g, f, da, db = nets.values()
    gen = list(g.parameters()) + list(f.parameters())
    optim = [torch.optim.Adam(params, lr=lr, betas=(.5, .999)) for params, lr in (
        (gen, .0001), (da.parameters(), .0002), (db.parameters(), .0002))]
    rng = np.random.default_rng(SEED + uid)
    batches = math.ceil(len(fit) / BATCH)
    start = 0
    if path.exists():
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        assert ckpt['protocol'] == (uid, EPOCHS, BATCH, len(fit))
        start = ckpt['step']
        for name, model in nets.items():
            model.load_state_dict(ckpt['models'][name])
        for op, state in zip(optim, ckpt['optimizer']):
            op.load_state_dict(state)
        torch.set_rng_state(ckpt['torch_rng'])
        if device.type == 'cuda' and 'cuda_rng' in ckpt:
            torch.cuda.set_rng_state(ckpt['cuda_rng'], device=device)
    wgan = original.WGANLoss()
    frequency = original.helpers['FrequencyAwareLoss']()
    smooth = original.helpers['SpectralSmoothLoss']()
    feature = original.helpers['FeatureMatchingLoss']()
    began = time.perf_counter()
    stop = EPOCHS * batches
    for epoch in range(EPOCHS):
        order = rng.permutation(fit)
        if (epoch + 1) * batches <= start:
            continue
        for j, ids in enumerate(np.array_split(order, batches)):
            step = epoch * batches + j
            if step < start:
                continue
            rate = (epoch + 1) / 50 if epoch < 50 else min(1., (350 - epoch) / 50)
            for op, lr in zip(optim, (.0001, .0002, .0002)):
                op.param_groups[0]['lr'] = lr * rate
            w = original.helpers['get_dynamic_lambda'](epoch)
            a, b = x[ids], y[ids]
            da.requires_grad_(True)
            db.requires_grad_(True)
            with torch.no_grad():
                ga, fb = g(a), f(b)
            for _ in range(5 if epoch < 50 else 2):
                for d, opt, real, fake in zip((da, db), optim[1:], (a, b), (fb, ga)):
                    opt.zero_grad()
                    loss = wgan.discriminator_loss(d(real), d(fake)) + 10 * original.gradient_penalty(d, real, fake)
                    loss.backward()
                    opt.step()
            da.requires_grad_(False)
            db.requires_grad_(False)
            optim[0].zero_grad()
            ga, fb = g(a), f(b)
            xa, yb = f(ga), g(fb)
            dx, fx = da(fb, return_feats=True)
            dy, fy = db(ga, return_feats=True)
            _, rx = da(a, return_feats=True)
            _, ry = db(b, return_feats=True)
            weights = (w['adv'], w['rec'], w['cycle'], w['identity'])
            loss = original.generator_loss(dx, a, fb, xa, f(a), *weights)[0]
            loss = loss + original.generator_loss(dy, b, ga, yb, g(b), *weights)[0]
            loss = loss + w['feat_match'] * (feature(rx, fx) + 2 * feature(ry, fy))
            loss = loss + w['freq'] * frequency(xa, a) + w['smooth'] * (smooth(fb) + smooth(xa))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen, 1, error_if_nonfinite=True)
            optim[0].step()
            completed = step + 1
            if completed <= 2 or completed % batches == 0:
                state = dict(protocol=(uid, EPOCHS, BATCH, len(fit)), step=completed,
                             models={n: m.state_dict() for n, m in nets.items()},
                             optimizer=[o.state_dict() for o in optim], torch_rng=torch.get_rng_state())
                if device.type == 'cuda':
                    state['cuda_rng'] = torch.cuda.get_rng_state(device)
                replay.save(path, state)
                status = dict(owner=uid, step=completed, target=stop, device=str(device),
                              loss=float(loss.detach()), elapsed=time.perf_counter() - began)
                replay.write(OUT / f'owner{uid:02}_progress_public.json', status)
                print(status, flush=True)
    replay.save(done, dict(owner=uid, steps=stop, G=g.state_dict(), F=f.state_dict()))
    path.unlink()


@torch.inference_mode()
def evaluate(owners, d, ix, raw):
    used, users, words, vocab, enroll, cal, query = controls.protocol(d)
    for uid in owners:
        path = OUT / f'owner{uid:02}_full_private.pt'
        out = OUT / f'owner{uid:02}_readout_private.npz'
        if not path.exists() or out.exists():
            continue
        fit = ix['fit'][d['user'][ix['fit']] == uid]
        model = torch.load(path, map_location='cpu', weights_only=True)
        g, f = original.GeneratorAccToAudio().eval(), original.GeneratorAudioToAcc().eval()
        g.load_state_dict(model['G'])
        f.load_state_dict(model['F'])
        _, profile = original.encoding(g, f, original.scale(raw, fit)[np.r_[fit, used]])
        z = replay.unit(StandardScaler().fit(profile[:len(fit)]).transform(profile[len(fit):]))
        np.savez_compressed(out, profile=z, sample_id=d['sample_id'][used])
    if not all((OUT / f'owner{u:02}_readout_private.npz').exists() for u in backend.USERS):
        return
    with np.load(controls.BASELINE / 'backend_views_private.npz') as original_views:
        np.testing.assert_array_equal(original_views['sample_id'], d['sample_id'][used])
        acc, pilot = original_views['ACC'], original_views['cycle256']
    rows = []
    for uid in backend.USERS:
        with np.load(OUT / f'owner{uid:02}_readout_private.npz') as saved:
            np.testing.assert_array_equal(saved['sample_id'], d['sample_id'][used])
            rows.append(saved['profile'])
    full = np.concatenate((acc, .5 * np.stack(rows)), axis=2) / np.sqrt(1.25)
    evaluation = np.r_[cal, query]
    truth = users[evaluation, None] == backend.USERS
    results = {}
    for name, view in [('ACC', acc), ('pilot', pilot), ('full', full)]:
        scores = controls.score(view, users, vocab, enroll, evaluation, words, 3, 'per_word')
        results[name] = controls.evaluate(scores, truth, len(cal), .05, False)
    replay.write(controls.OUT / 'p0_full_summary_public.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owners', nargs='+', type=int, choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        d, ix, a, b = original.prepare()
        for uid in args.owners:
            fit = ix['fit'][d['user'][ix['fit']] == uid]
            assert len(fit) == 208
            train_owner(uid, a, b, fit, torch.device(args.device))
            evaluate([uid], d, ix, a)
