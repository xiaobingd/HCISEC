"""Run fixed-gallery acoustic target decomposition on the historical protocol."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'audio_prediction_revisit_20261201'))
import evaluate_word_transfer as ev
from context import CACHE, SOURCE, ROOT, FOLDS, DEV, OPT, tensor_hash
from matched_k12_coverage import EN, ZH, make_scorer, write_json
from objective import Predictor, grouped_huber
from operating_targets import training_spaces, threshold
from refine_p3_channels import space
from verify import independent_metrics
from architecture import model_for

OUT = ROOT / 'outputs/vr261203_acoustic_information_decomposition'
GALLERY = (20, 21, 22, 35)
ARCHIVED = {'ACC': 'ACC', 'D0': 'P3', 'D10': 'P4', 'D11': 'P5'}
ARMS = ('ACC', 'D0', 'D0c', *(f'D{i}' for i in range(1, 13)))

def cost_scorer(spaces, reg):
    partitions = np.array([[[0,1],[2,3]], [[0,2],[1,3]], [[0,3],[1,2]]])
    members = []
    for _, z, _, anchor in spaces.values():
        means = z[reg].mean(2)
        directions = ev.unit(means)
        within = np.stack([(directions[:,a]*directions[:,b]).sum(-1) +
                           (directions[:,c]*directions[:,d]).sum(-1)
                           for (a,b),(c,d) in partitions], axis=1)
        pairs = partitions[within.argmax(1)]
        centers = means[np.arange(len(ev.USERS))[:,None,None],pairs].mean(2)
        members.append((z, ev.unit(ev.unit(centers) + anchor[:,None])))

    def score(index):
        return ev.margin(np.mean([np.maximum(ev.cos(z[index], p[:,0]), ev.cos(z[index], p[:,1]))
                                  for z,p in members], axis=0))
    return score


def decompose(a, users, words, valid):
    """Fit balanced cell means and verify the weighted ANOVA decomposition."""
    vocab = np.unique(words[valid])
    cells = [[np.flatnonzero(valid & (users == u) & (words == w))
              for w in vocab] for u in ev.USERS]
    assert all(len(i) for row in cells for i in row)
    means = np.array([[a[i].mean(0) for i in row] for row in cells])
    mu = means.mean((0, 1))
    identity = means.mean(1) - mu
    content = means.mean(0) - mu
    interaction = means - mu - identity[:, None] - content[None, :]
    names = ('I', 'C', 'J', 'R')
    components = np.zeros((len(a), 4, a.shape[1]))
    weights = np.zeros(len(a))
    for u, row in enumerate(cells):
        for w, indices in enumerate(row):
            components[indices, 0] = identity[u]
            components[indices, 1] = content[w]
            components[indices, 2] = interaction[u, w]
            components[indices, 3] = a[indices] - means[u, w]
            weights[indices] = 1 / (means.shape[0] * means.shape[1] * len(indices))
    reconstruction = np.max(abs(components[valid].sum(1) + mu - a[valid]))
    assert reconstruction < 1e-10
    assert np.max(abs(interaction.mean(0))) < 1e-10
    assert np.max(abs(interaction.mean(1))) < 1e-10
    shares, rms, orthogonality = {}, {}, {}
    for label, sl in [('all', slice(None)), ('pitch7', slice(7)), ('spectrum32', slice(7, None))]:
        comp = components[:, :, sl]
        gram = np.einsum('n,nid,njd->ij', weights, comp, comp)
        rms[label] = float(np.sqrt(gram.trace() / comp.shape[-1]))
        off = np.max(abs(gram - np.diag(gram.diagonal())))
        assert off < 1e-10
        orthogonality[label] = float(off)
        shares[label] = dict(zip(names, (gram.diagonal() / gram.trace()).tolist()))
    audit = dict(cells=int(means.shape[0]*means.shape[1]), windows=int(valid.sum()),
                 reconstruction=float(reconstruction), orthogonality=orthogonality,
                 variance_shares=shares)
    return components.transpose(1, 0, 2), identity, mu, rms, audit


def targets(a, users, words, valid, seed):
    (identity, content, interaction, residual), centers, mu, rms, audit = decompose(
        a, users, words, valid)
    rng = np.random.default_rng([261203, seed])
    codes = rng.normal(size=centers.shape)
    codes -= codes.mean(0, keepdims=True)
    for sl in (slice(7), slice(7, None)):
        codes[:, sl] *= np.linalg.norm(centers[:, sl]) / np.linalg.norm(codes[:, sl])
    order = np.arange(len(centers))
    perm = rng.permutation(order)
    while np.any(perm == order):
        perm = rng.permutation(order)
    return dict(D0c=a-mu, D1=identity, D2=content, D3=interaction,
                D4=identity+interaction+residual, D5=residual, D6=identity+interaction,
                D7=content+interaction+residual, D8=codes[users-1],
                D9=centers[perm][users-1]), rms, audit


def identity_loss(pred, classifiers, users, words):
    z = F.normalize(pred, dim=1)
    ce = F.cross_entropy(16*z @ F.normalize(classifiers, dim=1).T, users-1)
    logits = z @ z.T / .1
    diagonal = torch.eye(len(z), dtype=torch.bool)
    same_user = users[:, None] == users
    positives = same_user & (words[:, None] != words)
    allowed = ~same_user | positives
    normalizer = torch.logsumexp(logits.masked_fill(~allowed | diagonal, -torch.inf), 1)
    assert positives.any(1).all()
    return ce + .1 * (normalizer - (logits*positives).sum(1)/positives.sum(1)).mean()


def local_identity_loss(whole, local, usable, users, words):
    """Predict a cross-word identity prototype from each short ACC segment."""
    z = F.normalize(whole.detach(),dim=1)
    support = (words[:,None,None] != words[None,:,None]) & (
        users[None,:,None] == torch.arange(1,11)[None,None,:])
    prototypes = F.normalize(torch.einsum('bnu,nd->bud',support.to(z.dtype),z),dim=2)
    assert support.any(1).all()
    logits = torch.einsum('btd,bud->btu',F.normalize(local,dim=2),prototypes)/.1
    losses = F.cross_entropy(logits.transpose(1,2),(users-1)[:,None].expand_as(usable),reduction='none')
    return (losses*usable).sum()/usable.sum().clamp_min(1)


def train(seed, fold, arm, x, valid, batches, labels, words, target, mask):
    torch.manual_seed(seed)
    model = Predictor('P3') if args.architecture == 'original' else model_for(args.architecture)
    initial = tensor_hash(model.state_dict())
    parameters = list(model.parameters())
    classifier = None
    if arm == 'D12':
        classifier = torch.nn.Parameter(torch.randn(10, 39))
        parameters.append(classifier)
    optimizer = torch.optim.AdamW(parameters, lr=.0003, weight_decay=.01)
    trace = []
    for step, batch in enumerate(batches, 1):
        optimizer.zero_grad()
        fine = args.architecture == 'fine_local'
        if fine:
            pred, local, usable = model(x[batch],valid[batch],segments=True)
        else:
            pred = model(x[batch], valid[batch])
        loss = (identity_loss(pred, classifier, labels[batch], words[batch]) if classifier is not None
                else grouped_huber(pred, target[batch], mask[batch]))
        if fine:
            loss = loss + .1 * local_identity_loss(pred,local,usable,labels[batch],words[batch])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            trace.append(dict(step=step, loss=float(loss.detach()), grad=float(grad),
                              mean_output_norm=float(pred.detach().norm(dim=1).mean())))
    audit = dict(seed=seed, fold=fold, arm=arm, parameters=sum(p.numel() for p in parameters),
                 initial_sha256=initial, batch_sha256=hashlib.sha256(batches.tobytes()).hexdigest(),
                 trace=trace)
    if target is not None:
        audit['target_sha256'] = hashlib.sha256(target.numpy()[mask.numpy()].tobytes()).hexdigest()
    return model, audit


def run(_out, private, models, tasks, users, words, _roles, _prov, evaluation, _confirmed):
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(SOURCE/'acc_private.npz') as data, np.load(CACHE/'reference_embeddings_private.npz') as ref:
        raw, valid = data['acc'], data['valid']
        all_users, all_words, order = data['user'], data['word'], data['ordinal'][evaluation]
        idx, refs = ref['indices'], ref['embeddings']
    with np.load(CACHE/'acoustic_features_private.npz') as audio:
        assert np.array_equal(audio['indices'], idx)
        audio_features, audio_valid = audio['features'].astype(float), audio['valid'].astype(bool)
    assert not np.isin(idx, evaluation).any()
    train_users, train_words = all_users[idx], all_words[idx]
    reg = np.array([[i for word in GALLERY for i in sorted(
        np.flatnonzero((users == uid) & (words == word)), key=lambda j: order[j])[:3]]
        for uid in ev.USERS])
    _, _, cal, query = tasks[-1]
    query = query[~np.isin(words[query], EN + ZH)]
    splits = [('dev', int(word), np.flatnonzero(np.isin(words, [v for v in DEV if v != word])),
               np.flatnonzero(words == word)) for word in DEV] + [('history', None, cal, query)]
    assert reg.shape == (10, 12) and (len(cal), len(query)) == (233, 647)
    assert sum(len(q) for stage, _, _, q in splits if stage == 'dev') == 197
    for _, _, c, q in splits:
        assert not np.isin(words[reg], words[np.r_[c, q]]).any()
        assert not np.isin(words[c], words[q]).any()

    for seed in args.seeds:
        for arm in args.arms:
            architecture = '' if args.architecture == 'original' else args.architecture + '_'
            tag = architecture + ('cost_' if args.registration_cost else 'rms_' if args.rms else '') + f'{arm}_seed{seed}'
            path = OUT / f'{tag}_public.json'
            if path.exists():
                continue
            train_audit, decomposition, observation = [], [], []
            if arm in ARCHIVED and args.architecture == 'original':
                original = ARCHIVED[arm]
                spaces = training_spaces(private, original,
                    {k: v for k, v in models[original].items() if k[1] == seed})
            else:
                spaces = {}
                for fold, held in enumerate(FOLDS):
                    with np.load(private/f'seed{seed}'/f'targets_fold{fold}_private.npz') as cache:
                        assert np.array_equal(cache['indices'], idx)
                        mask = cache['mask'].astype(bool)
                        a = cache['target'].astype(float)
                        batches = cache['batches']
                    fit = ~np.isin(train_words, held)
                    assert np.all(fit[batches]) and np.all(fit[mask]) and len(batches) == 500
                    assert mask.sum() and np.isfinite(a[mask]).all()
                    decomposed, rms, audit = targets(a, train_users, train_words, mask, seed)
                    decomposition.append(dict(fold=fold, **audit))
                    target = a if arm == 'D0' else decomposed.get(arm)
                    if target is not None and args.rms:
                        for key, sl in [('pitch7', slice(7)), ('spectrum32', slice(7, None))]:
                            # Reuse equal-cell averaging for the combined targets.
                            per_cell = [np.mean(target[mask & (train_users == uid) &
                                (train_words == word), sl]**2) for uid in ev.USERS
                                for word in np.unique(train_words[mask])]
                            scale = np.sqrt(np.mean(per_cell))
                            assert scale >= 1e-6
                            target[:, sl] *= rms[key] / scale
                    with np.load(CACHE/f'normalization_fold{fold}_private.npz') as norm:
                        mean, std = norm['mean'][None,:,None], norm['std'][None,:,None]
                    x = torch.tensor((raw[idx]-mean)/std)
                    model, log = train(seed, fold, arm, x, torch.tensor(valid[idx]), batches,
                        torch.tensor(train_users, dtype=torch.long), torch.tensor(train_words),
                        None if target is None else torch.tensor(np.where(mask[:,None], target, 0), dtype=torch.float32),
                        torch.tensor(mask))
                    train_audit.append(log)
                    held_out = ~fit
                    held_pred = ev.forward(model, x[held_out], torch.tensor(valid[idx][held_out]))
                    test_pred = ev.forward(model, torch.tensor((raw[evaluation]-mean)/std),
                                           torch.tensor(valid[evaluation]))
                    train_z = ev.unit(np.column_stack([refs[fold][held_out], .5*ev.unit(held_pred)]))
                    test_z = ev.unit(np.column_stack([models['ACC'][fold, seed], .5*ev.unit(test_pred)]))
                    spaces[fold] = space(train_z, test_z, train_users[held_out], train_words[held_out])
                    observation.append(dict(fold=fold, mean_output_norm=float(np.linalg.norm(held_pred,axis=1).mean())))
                    print(tag, 'fold', fold, 'finished', flush=True)
            rows = []
            for count in ((3,2,1) if args.registration_cost else (3,)):
                original = make_scorer(spaces, {f: {} for f in spaces}, reg, 'dual')
                scorer = cost_scorer(spaces, reg.reshape(10,4,3)[:,:,:count]) if args.registration_cost else original
                for stage, word, c, q in splits:
                    calibration = scorer(c)
                    cutoff = threshold(calibration, users[c], 'far5')
                    scores = scorer(q)
                    if args.registration_cost and count == 3:
                        np.testing.assert_allclose(calibration, original(c), atol=1e-12, rtol=0)
                        np.testing.assert_allclose(scores, original(q), atol=1e-12, rtol=0)
                    for j, uid in enumerate(ev.USERS):
                        row = dict(stage=stage, word=word, user=int(uid), seed=seed, arm=arm,
                                   **independent_metrics(users[q] == uid, scores[:,j], cutoff))
                        if args.registration_cost:
                            row['K'] = 4*count
                        rows.append(row)
            temporary = path.with_suffix('.tmp')
            write_json(temporary, dict(arm=arm, seed=seed, rows=rows, decomposition=decomposition,
                training=train_audit, held_word_diagnostics=observation, gallery=GALLERY,
                archive=ARCHIVED.get(arm), evaluation_audio_reads=0))
            temporary.replace(path)
            print(tag, 'complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--seeds', nargs='+', type=int, choices=ev.SEEDS, default=ev.SEEDS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--rms', action='store_true')
    parser.add_argument('--registration-cost', action='store_true')
    parser.add_argument('--architecture',
                        choices=['original','multiscale','plain','attention_cnn','attention_multiscale',
                                 'frequency_cnn','redim_time','fine_local'],
                        default='original')
    args = parser.parse_args()
    if args.architecture != 'original' and (args.rms or set(args.arms)-{'D0','D12'}):
        parser.error('Residual architectures require D0 and/or D12 at the original target scale.')
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        ev.run(coverage_confirmation=True, coverage_runner=run)
