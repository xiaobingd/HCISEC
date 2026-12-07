"""Three-axis Mei CycleGAN and same-word verification loss on the 40-word split."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import run_all40_registration_only as base
import finetune_cycle_registration as registration
from mei9_closed_personal_cycle import Generator, Discriminator, pooled


OUT = base.OUT / 'mei_identity_cycle'
METHODS = ('mei', 'identity_only', 'mei_identity')
STATS_METHODS = ('mei_stats_fixed', 'mei_stats_adaptive')
REPEAT_METHODS = ('mei_repeat', 'mei_repeat_guard')
ACC_CONTROL = 'acc_repeat'
STEPS = base.TRAINING_STEPS
BRANCHES = ('input256', 'cycle256', 'cycle_stats720')
PROBE_WORDS = np.arange(0, 40, 4)
IDENTITY_WORDS = np.setdiff1d(np.arange(40), PROBE_WORDS)


def three_axis_acc(sample_ids):
    with np.load(base.replay.DATA / 'paired_raw_acc_private.npz') as source:
        np.testing.assert_array_equal(source['sample_id'], sample_ids)
        return F.interpolate(torch.from_numpy(source['spectrum']), size=(40, 32),
                             mode='bilinear', align_corners=True)


def mei_audio(wave):
    wave = wave - wave.mean()
    freq, _, spec = signal.stft(wave.astype(np.float64), 16_000, nperseg=4096,
                                noverlap=3072, nfft=16_384, boundary=None, padded=False)
    log_power = np.log(np.abs(spec) ** 2 + 1e-20)
    grid = np.geomspace(50, 7600, 40)
    bands = np.stack([np.interp(grid, freq, column) for column in log_power.T], axis=1)
    time = np.arange(bands.shape[1])
    return np.stack([np.interp(np.linspace(0, time[-1], 32), time, band) for band in bands]).astype('float32')


def prepare(owners):
    sample_ids, _, _, enroll, _, _ = base.protocol()
    raw = three_axis_acc(sample_ids)
    acc = np.zeros((max(owners), 40, 3, 3, 40, 32), dtype=np.float32)
    audio = np.zeros((max(owners), 40, 3, 1, 40, 32), dtype=np.float32)
    for owner in owners:
        ids = enroll[owner - 1]
        waves = registration.enrollment_waveforms(sample_ids[ids.ravel()])
        acc[owner - 1] = raw[ids].numpy()
        audio[owner - 1] = np.stack([mei_audio(wave) for wave in waves]).reshape(40, 3, 1, 40, 32)
        print(f'U{owner:02} 120 paired registration takes ready', flush=True)
    np.savez_compressed(OUT / 'enrollment_private.npz', acc=acc, audio=audio)


def acc_scale(x, own):
    dimensions = (0, 2, 3)
    return ((x - own.mean(dimensions, keepdim=True)) /
            (3 * own.std(dimensions, unbiased=False, keepdim=True).clamp_min(1e-8))).clamp(-1, 1)


def verification_episode(g, acc, target, rng):
    words = rng.choice(40, 4, replace=False)
    other = np.flatnonzero(np.arange(len(acc)) != target)
    positives = np.stack([rng.permutation(3) for _ in words])
    genuine = acc[target, words[:, None], positives]
    impostors = acc[other[None, :], words[:, None], rng.integers(3, size=(len(words), len(other)))]
    items = torch.cat((genuine, impostors), dim=1)
    z = F.normalize(pooled(g.encoder(items.flatten(0, 1)))).reshape(len(words), 5, -1)
    prototype = F.normalize(z[:, :2].mean(1))
    scores = (z[:, 2:] * prototype[:, None]).sum(-1)
    return F.softplus(10 * (.15 + scores[:, 1:] - scores[:, :1])).mean()


def cycle_statistics(reconstructed):
    mean = reconstructed.mean(-1)
    shaped = mean - mean.mean(-1, keepdim=True)
    spread = reconstructed.std(-1, unbiased=False)
    parts = [segment.mean(-1) - mean for segment in reconstructed.split(8, dim=-1)]
    return torch.cat([v.flatten(1) for v in (shaped, spread, *parts)], 1)


def encoded_cycle_statistics(g, f, items):
    reconstructed = f(g(items.flatten(0, 2)))
    return F.normalize(cycle_statistics(reconstructed)).reshape(*items.shape[:3], -1)


def episode_margins(z, target, held):
    # Each word and identity contributes two support takes and one distinct probe take.
    others = np.flatnonzero(np.arange(z.shape[1]) != target)
    margins = []
    for take in held:
        support = [i for i in range(3) if i != take]
        prototype = F.normalize(z[:, :, support].mean(2), dim=-1)
        similarity = z[:, :, take] @ prototype.transpose(-2, -1)
        score = similarity[:, :, target] - similarity[:, :, others].amax(dim=-1)
        margins.append(score[:, target, None] - score[:, others])
    return torch.cat(margins, dim=0)


def stats_margins(g, f, acc, target, words, held):
    z = encoded_cycle_statistics(g, f, acc[:, words].transpose(0, 1))
    return episode_margins(z, target, held)


def repeat_identity_loss(g, f, acc, target, rng, guard):
    words = rng.choice(IDENTITY_WORDS, 3, replace=False)
    selected = acc[:, words] if guard else acc[target:target + 1, words]
    z = encoded_cycle_statistics(g, f, selected.transpose(0, 1))
    genuine = z[:, target if guard else 0]
    rows, cols = torch.triu_indices(genuine.shape[1], genuine.shape[1], offset=1, device=z.device)
    repeat = (1 - (genuine[:, rows] * genuine[:, cols]).sum(-1)).mean()
    if guard:
        margins = episode_margins(z, target, [int(rng.integers(3))])
        return 2 * repeat + .25 * F.softplus(10 * (.15 - margins)).mean()
    return 2 * repeat


def train(owner, method, acc, audio, device, holdout_take=None):
    path = OUT / f'u{owner:02}_{method}_private.pt'
    if path.is_file():
        return
    target = owner - 1
    if target >= len(acc):
        raise ValueError('The enrollment pack is missing the requested user')
    if method not in ('mei', 'mei_repeat', ACC_CONTROL) and len(acc) != 3:
        raise ValueError('The three-user identity controls require their original cohort')
    torch.manual_seed(42)
    rng = np.random.default_rng(42 + owner)
    episodic_rng = np.random.default_rng(8400 + owner)
    g = Generator(3, 1).to(device)
    own = acc[target].flatten(0, 1)
    acc = acc_scale(acc, own).to(device)
    own = acc[target].flatten(0, 1)
    if method == 'identity_only':
        weights = list(g.encoder.parameters())
    else:
        f = Generator(1, 3).to(device)
        weights = list(g.parameters()) + list(f.parameters())
        if method != ACC_CONTROL:
            paired = audio[target].flatten(0, 1)
            spread = paired.std(unbiased=False)
            if not torch.isfinite(spread) or spread <= 0:
                raise ValueError('The requested user is missing paired training Audio')
            paired = ((paired - paired.mean()) / (3 * spread)).clamp(-1, 1).to(device)
            da, db = Discriminator(3).to(device), Discriminator(1).to(device)
            discriminators = list(da.parameters()) + list(db.parameters())
            disc_opt = torch.optim.Adam(discriminators, lr=2e-4, betas=(.5, .999))
    opt = torch.optim.Adam(weights, lr=2e-4, betas=(.5, .999))
    identity_weight = 1.
    weight_history = []
    for step in range(1, STEPS + 1):
        lr = 2e-4 * min(1, 2 * (STEPS - step + 1) / STEPS)
        opt.param_groups[0]['lr'] = lr
        ids = rng.choice(len(own), 16, replace=False)
        if method == ACC_CONTROL:
            a = own[ids]
            gen = 10 * F.l1_loss(f(g(a)), a)
        elif method != 'identity_only':
            for p in discriminators:
                p.requires_grad_(False)
            a, b = own[ids], paired[ids]
            fb, fa = g(a), f(b)
            pair = F.l1_loss(fb, b) + F.l1_loss(fa, a)
            cyc = F.l1_loss(f(fb), a) + F.l1_loss(g(fa), b)
            gen = (db(fb) - 1).square().mean() + (da(fa) - 1).square().mean() + 10 * (pair + cyc)
        else:
            gen = own.new_zeros(())
        if method != 'mei':
            if method in STATS_METHODS:
                if method == 'mei_stats_adaptive' and step >= 401 and (step - 1) % 200 == 0:
                    with torch.no_grad():
                        margins = stats_margins(g, f, acc, target, PROBE_WORDS, range(3))
                        win_rate = (margins > 0).float().mean().item()
                    desired = .25 + .75 * min(1., max(0., 2 * win_rate - 1))
                    identity_weight = .5 * (identity_weight + desired)
                    weight_history.append(dict(step=step, registration_win_rate=win_rate,
                                               identity_weight=identity_weight))
                words = episodic_rng.choice(IDENTITY_WORDS, 3, replace=False)
                held = [int(episodic_rng.integers(3))]
                margins = stats_margins(g, f, acc, target, words, held)
                identity = F.softplus(10 * (.15 - margins)).mean()
            elif method in REPEAT_METHODS + (ACC_CONTROL,):
                identity = repeat_identity_loss(g, f, acc, target, episodic_rng, method == 'mei_repeat_guard')
            else:
                identity = verification_episode(g, acc, target, episodic_rng)
            if step == 1:
                parts = [g.encoder] + ([f.encoder] if method in STATS_METHODS + REPEAT_METHODS + (ACC_CONTROL,) else [])
                norms = []
                for part in parts:
                    grads = torch.autograd.grad(identity, list(part.parameters()), retain_graph=True)
                    norms.append(sum(grad.square().sum() for grad in grads).sqrt().item())
                assert all(norm > 0 for norm in norms)
                base.replay.write(OUT / f'u{owner:02}_{method}_gradient_public.json',
                                  dict(encoder_grad_norm=norms[0], encoder_gradient_norms=norms))
            gen = gen + identity_weight * identity
        opt.zero_grad()
        gen.backward()
        torch.nn.utils.clip_grad_norm_(weights, 5, error_if_nonfinite=True)
        opt.step()
        if method not in ('identity_only', ACC_CONTROL):
            disc_opt.param_groups[0]['lr'] = lr
            for p in discriminators:
                p.requires_grad_(True)
            dl = .5 * ((da(a) - 1).square().mean() + da(fa.detach()).square().mean() +
                       (db(b) - 1).square().mean() + db(fb.detach()).square().mean())
            disc_opt.zero_grad()
            dl.backward()
            disc_opt.step()
        if step == 1 or step % 100 == 0:
            print(f'U{owner:02} {method} {step}/{STEPS} loss={gen.item():.5f}', flush=True)
    checkpoint = dict(owner=owner, method=method, steps=STEPS, G=g.state_dict())
    if holdout_take is not None:
        checkpoint['holdout_take'] = holdout_take
    if method != 'identity_only':
        checkpoint['F'] = f.state_dict()
    if method in STATS_METHODS:
        checkpoint['weight_history'] = weight_history
    base.replay.save(path, checkpoint)


@torch.inference_mode()
def features(g, f, x, stats_only=False):
    if stats_only and f is None:
        raise ValueError('Cycle statistics require both reconstruction networks')
    names = BRANCHES[2:] if stats_only else BRANCHES if f is not None else BRANCHES[:1]
    result = {name: [] for name in names}
    for batch in x.split(32):
        if not stats_only:
            result['input256'].append(pooled(g.encoder(batch)))
        if f is not None:
            reconstructed = f(g(batch))
            if not stats_only:
                result['cycle256'].append(pooled(g.encoder(reconstructed)))
            result['cycle_stats720'].append(cycle_statistics(reconstructed))
    return {key: torch.cat(values).numpy() for key, values in result.items()}


def evaluate(owner, method, stats_only=False):
    ids, users, words, enroll, cal, query = base.protocol()
    acc = base.train_acc(ids, users, enroll)
    raw = three_axis_acc(ids)
    own = enroll[owner - 1].ravel()
    white_fit = enroll[:, :, 0].ravel()
    ck = torch.load(OUT / f'u{owner:02}_{method}_private.pt', map_location='cpu', weights_only=True)
    assert (ck['owner'], ck['steps'], ck['method']) == (owner, STEPS, method)
    g = Generator(3, 1).eval()
    g.load_state_dict(ck['G'])
    f = None
    if 'F' in ck:
        f = Generator(1, 3).eval()
        f.load_state_dict(ck['F'])
    branches = features(g, f, acc_scale(raw, raw[own]), stats_only)
    inputs = {'ACC': acc}
    cycle_readout = None
    for name, z in branches.items():
        z = base.replay.unit(StandardScaler().fit(z[own]).transform(z))
        inputs[name] = np.column_stack((acc, .5 * z)) / np.sqrt(1.25)
        if name == 'cycle_stats720':
            cycle_readout = z
    results = {}
    rbf_results = {}
    evaluation = np.r_[cal, query]
    threshold_labels = users[cal] != owner
    for name, values in inputs.items():
        view = base.matched.pure.white_with_anchor(values[white_fit], users[white_fit], words[white_fit], values)[0]
        scores = base.matched.score_owner(view, None, owner, base.WORDS, enroll, evaluation, words)
        cal_scores, query_scores = np.split(scores, [len(cal)])
        cut = np.nextafter(np.quantile(cal_scores[threshold_labels], .95, method='higher'), np.inf)
        results[name] = base.replay.metrics(query_scores, users[query] == owner, cut)
        rbf_scores = np.empty(len(evaluation))
        for word in base.WORDS:
            fit = enroll[:, word].ravel()
            active = words[evaluation] == word
            svm = SVC(C=10, gamma='scale', class_weight='balanced')
            svm.fit(values[fit], users[fit] == owner)
            rbf_scores[active] = svm.decision_function(values[evaluation[active]])
        cal_scores, query_scores = np.split(rbf_scores, [len(cal)])
        cut = np.nextafter(np.quantile(cal_scores[threshold_labels], .95, method='higher'), np.inf)
        rbf_results[name] = base.replay.metrics(query_scores, users[query] == owner, cut)
    report = dict(owner=owner, method=method, steps=STEPS, words=40, training_repetitions=[1, 2, 3],
                  calibration_repetitions=[4, 5], query_repetitions=[6, 7, 8],
                  dimensions={name: v.shape[1] for name, v in branches.items()}, results=results,
                  sameword_rbf=rbf_results)
    if method in STATS_METHODS:
        report.update(identity_target='cycle_stats720', identity_probe_words=PROBE_WORDS.tolist(),
                      identity_weight_history=ck['weight_history'])
    if method in REPEAT_METHODS + (ACC_CONTROL,):
        from audit_all40_cycle_distances import distances
        query_cells = query.reshape(len(base.USERS), len(base.WORDS), 3)
        report.update(identity_target='cycle_stats720', identity_repeat_weight=2,
                      identity_guard_weight=.25 if method == 'mei_repeat_guard' else 0,
                      cycle_geometry=distances(cycle_readout, owner, enroll, query_cells))
        if method == ACC_CONTROL:
            report.update(training_modalities=['ACC'], matching_inference_architecture='G(3,1) and F(1,3)',
                          reconstruction_loss='ACC self-reconstruction L1')
    base.replay.write(OUT / f'u{owner:02}_{method}_public.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train', 'evaluate'))
    parser.add_argument('--owners', nargs='+', type=int, choices=range(1, 11), default=[1, 2, 3])
    parser.add_argument('--methods', nargs='+', choices=METHODS + STATS_METHODS + REPEAT_METHODS + (ACC_CONTROL,), default=METHODS)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--holdout-take', type=int, choices=(1, 2, 3),
                        help='Exclude one registration take from repeat-only training')
    parser.add_argument('--stats-only', action='store_true', help='Evaluate cycle statistics and ACC only')
    args = parser.parse_args()
    if args.holdout_take is not None:
        if args.stage != 'train' or args.methods != ['mei_repeat'] or args.output_dir is None:
            parser.error('--holdout-take requires train --methods mei_repeat and a separate --output-dir')
    if args.output_dir is not None:
        OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        if args.stage == 'prepare':
            prepare(args.owners)
        elif args.stage == 'train':
            with np.load(OUT / 'enrollment_private.npz') as data:
                a, b = (torch.from_numpy(data[k]) for k in ('acc', 'audio'))
            assert a.shape[1:] == (40, 3, 3, 40, 32) and b.shape == (len(a), 40, 3, 1, 40, 32)
            if args.holdout_take is not None:
                keep = [i for i in range(3) if i != args.holdout_take - 1]
                a, b = a[:, :, keep], b[:, :, keep]
            for owner in args.owners:
                for method in args.methods:
                    train(owner, method, a, b, torch.device(args.device), args.holdout_take)
        else:
            for owner in args.owners:
                for method in args.methods:
                    evaluate(owner, method, args.stats_only)
