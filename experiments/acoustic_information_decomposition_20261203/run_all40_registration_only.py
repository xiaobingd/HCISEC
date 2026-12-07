"""Forty-word verification with training and enrollment restricted to takes 1–3."""

import argparse
import math

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

import compare_cycle_white_backend as matched
import finetune_cycle_registration as registration
import train_full_independent_cycle as training


replay = matched.replay
cycle = matched.cycle
OUT = matched.controls.OUT / 'all40_registration_only'
WORDS = np.arange(40)
USERS = matched.backend.USERS
TRAINING_STEPS = training.EPOCHS * math.ceil(120 / training.BATCH)


def protocol():
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as data:
        sample_ids, users, words = (data[k] for k in ('sample_id', 'user', 'word'))
    fields = np.array([tuple(map(int, s.split('_'))) for s in sample_ids])
    np.testing.assert_array_equal(fields[:, :2], np.column_stack((users, words)))
    cells = np.empty((len(USERS), len(WORDS), 8), dtype=int)
    assert len(fields) == cells.size and len(np.unique(fields, axis=0)) == cells.size
    cells[users - 1, words, fields[:, 2]] = np.arange(len(fields))
    expected = np.stack(np.meshgrid(USERS, WORDS, np.arange(8), indexing='ij'), axis=-1)
    np.testing.assert_array_equal(fields[cells], expected)
    return sample_ids, users, words, cells[:, :, :3], cells[:, :, 3:5].ravel(), cells[:, :, 5:].ravel()


def prepare_cycle(owners, sample_ids, enroll):
    with np.load(cycle.OUT / 'frontend_private.npz') as frontend:
        np.testing.assert_array_equal(frontend['sample_id'], sample_ids)
        acc = frontend['acc']
    for owner in owners:
        ids = enroll[owner - 1].ravel()
        audio = registration.enrollment_mel(sample_ids[ids]).numpy()
        assert acc[ids].shape == audio.shape == (120, 1, 40, 32)
        np.savez_compressed(OUT / f'owner{owner:02}_enrollment_private.npz', acc=acc[ids], audio=audio)


def train_acc(sample_ids, users, enroll, output_dir=OUT):
    path = output_dir / 'acc_enrollment_embeddings_private.npz'
    if path.is_file():
        with np.load(path) as cache:
            np.testing.assert_array_equal(cache['sample_id'], sample_ids)
            return cache['embedding']
    with np.load(replay.DATA / 'paired_raw_acc_private.npz') as paired, np.load(replay.DATA / 'stats27_private.npz') as stats:
        np.testing.assert_array_equal(stats['sample_id'], sample_ids)
        spec = paired['spectrum'].reshape(len(sample_ids), 120, -1)
        features = np.column_stack((spec.mean(-1), spec.std(-1),
                                    *(part.mean(-1) for part in np.array_split(spec, 4, axis=-1)),
                                    paired['amplitude'], stats['features']))
    scaler = StandardScaler().fit(features[enroll.ravel()])
    x = torch.from_numpy(scaler.transform(features).astype('float32'))
    y = torch.from_numpy(users.astype('int64') - 1)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    encoder = nn.Sequential(nn.Linear(x.shape[1], 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 192))
    head = nn.Linear(192, len(USERS), bias=False)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=.001)
    groups = enroll.transpose(1, 0, 2)
    for _ in range(700):
        batch = groups[rng.choice(len(groups), 4, replace=False)]
        idx = np.take_along_axis(batch, rng.integers(enroll.shape[2], size=(4, len(USERS), 1)), axis=2).ravel()
        z = F.normalize(encoder(x[idx]))
        labels = y[idx]
        logits = 16 * z @ F.normalize(head.weight).T
        similarities = z @ z.T / .1
        diagonal = torch.eye(len(idx), dtype=torch.bool)
        positives = (labels[:, None] == labels) & ~diagonal
        log_prob = similarities - torch.logsumexp(similarities.masked_fill(diagonal, -torch.inf), 1, keepdim=True)
        loss = F.cross_entropy(logits, labels) - .1 * (log_prob * positives).sum(1).div(positives.sum(1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        embedding = F.normalize(encoder.eval()(x)).numpy()
    np.savez_compressed(path, sample_id=sample_ids, embedding=embedding)
    replay.save(output_dir / 'acc_encoder_private.pt', dict(encoder=encoder.state_dict(),
                mean=torch.from_numpy(scaler.mean_), scale=torch.from_numpy(scaler.scale_)))
    return embedding


def evaluate(owners, baseline_only):
    sample_ids, users, words, enroll, calibration, query = protocol()
    acc = train_acc(sample_ids, users, enroll)
    white_fit = enroll[:, :, 0].ravel()
    fit_args = users[white_fit], words[white_fit]
    acc_view = matched.pure.white_with_anchor(acc[white_fit], *fit_args, acc)[0]
    if not baseline_only:
        with np.load(cycle.OUT / 'frontend_private.npz') as frontend:
            np.testing.assert_array_equal(frontend['sample_id'], sample_ids)
            raw = torch.from_numpy(frontend['acc'])

    evaluation = np.r_[calibration, query]
    for owner in owners:
        models = {'ACC': acc_view}
        if not baseline_only:
            checkpoint = torch.load(OUT / f'owner{owner:02}_full_private.pt', map_location='cpu', weights_only=True)
            assert checkpoint['owner'] == owner and checkpoint['steps'] == TRAINING_STEPS
            g, f = cycle.GeneratorAccToAudio().eval(), cycle.GeneratorAudioToAcc().eval()
            g.load_state_dict(checkpoint['G'])
            f.load_state_dict(checkpoint['F'])
            own = enroll[owner - 1].ravel()
            with torch.inference_mode():
                branches = cycle.encoding(g, f, cycle.scale(raw, own))
            for name, z in zip(('direct', 'cycle'), branches):
                z = replay.unit(StandardScaler().fit(z[own]).transform(z))
                fused = np.column_stack((acc, .5 * z)) / np.sqrt(1.25)
                models[name] = matched.pure.white_with_anchor(fused[white_fit], *fit_args, fused)[0]
        results = {}
        negative = users[calibration] != owner
        truth = users[query] == owner
        for name, view in models.items():
            scores = matched.score_owner(view, None, owner, WORDS, enroll, evaluation, words)
            cal_scores, query_scores = np.split(scores, [len(calibration)])
            cut = np.nextafter(np.quantile(cal_scores[negative], .95, method='higher'), np.inf)
            results[name] = replay.metrics(query_scores, truth, cut)
        label = 'acc' if baseline_only else 'all_methods'
        report = dict(owner=owner, word_count=len(WORDS), train_repetitions=[1, 2, 3],
                      calibration_repetitions=[4, 5], query_repetitions=[6, 7, 8],
                      cycle_steps=None if baseline_only else TRAINING_STEPS,
                      acc_encoder_steps=700, results=results)
        replay.write(OUT / f'u{owner:02}_{label}_public.json', report)
        print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train-cycle', 'acc', 'evaluate'))
    parser.add_argument('--owners', nargs='+', type=int, choices=USERS, default=[1, 2, 3])
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        if args.stage == 'prepare':
            sample_ids, _, _, enroll, _, _ = protocol()
            prepare_cycle(args.owners, sample_ids, enroll)
        elif args.stage == 'train-cycle':
            for owner in args.owners:
                with np.load(OUT / f'owner{owner:02}_enrollment_private.npz') as data:
                    a, b = (torch.from_numpy(data[key]) for key in ('acc', 'audio'))
                assert a.shape == b.shape == (120, 1, 40, 32)
                training.train_owner(owner, a, b, np.arange(len(a)), torch.device(args.device),
                                     output_dir=OUT, checkpoint_epochs=5)
        else:
            evaluate(args.owners, args.stage == 'acc')
