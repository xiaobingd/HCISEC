"""C0 frozen personal/background residuals on the 40-word ACC-only protocol."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import audit_cycle_response_stage_a as stage_a


mei = stage_a.mei
base = mei.base


@torch.inference_mode()
def evaluate(owner, local_error=False, ten_users=False, device='cpu', packed_input=None, model_root=None):
    if packed_input is None:
        ids, users, words, enroll, cal, query = base.protocol()
        acc = base.train_acc(ids, users, enroll)
        raw = mei.three_axis_acc(ids)
    else:
        with np.load(packed_input) as packed:
            users, words, enroll, cal, query, acc = [packed[k] for k in ('users','words','enroll','cal','query','acc')]
            raw = torch.from_numpy(packed['raw'])
    assert not np.intersect1d(enroll, np.r_[cal, query]).size
    assert not np.intersect1d(cal, query).size
    ref = raw[enroll.ravel()].std((0, 2, 3), unbiased=False)[None, :, None, None]
    assert (ref > 0).all()
    models = []
    hashes = {}
    # Read only previously extracted registration spectral targets for the frozen Audio scale.
    cohort = tuple(range(1,11)) if ten_users else stage_a.OWNERS
    ten = base.OUT / 'ten_user_repeat' if model_root is None else model_root
    pack_dir = ten if ten_users else mei.OUT
    with np.load(pack_dir / 'enrollment_private.npz') as pack:
        reg_audio = torch.from_numpy(pack['audio'][:len(cohort)])
        np.testing.assert_array_equal(pack['acc'][:len(cohort)], raw[enroll[:len(cohort)]].numpy())
    for u in cohort:
        folder = ten if ten_users and u not in (2,3) else mei.OUT
        path = folder / f'u{u:02}_mei_private.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert (state['owner'], state['method'], state['steps']) == (u, 'mei', 2800)
        g, f = mei.Generator(3, 1).eval(), mei.Generator(1, 3).eval()
        g.load_state_dict(state['G'])
        f.load_state_dict(state['F'])
        x, a = raw[enroll[u-1].ravel()], reg_audio[u-1]
        axes = (0, 2, 3)
        scales = (x.mean(axes, keepdim=True), 3*x.std(axes, unbiased=False, keepdim=True),
                  a.mean(), 3*a.std(unbiased=False))
        models.append((g.to(device), f.to(device), *(s.to(device) for s in scales)))
        hashes[u] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert all((m[3] > 0).all() and m[5] > 0 for m in models)
    j = owner - 1
    g, _, xm, xs, am, ast = models[j]
    names = ('error_difference', 'normalized_error_difference') if local_error else (
        'input256', 'cycle256', 'cycle_stats720', 'personal', 'background', 'difference')
    data = {name: [] for name in names}
    scalar = []
    ref = ref.to(device)
    for batch in raw.split(32):
        x = batch.to(device)
        normalized = ((x-xm)/xs).clamp(-1, 1)
        h = g.encoder(normalized)
        generated = g.decoder(h)*ast+am
        response = [f(((generated-mean)/scale).clamp(-1, 1))*s+m
                    for _, f, m, s, mean, scale in models]
        own = response[j]
        background = torch.stack([p for i,p in enumerate(response) if i != j]).mean(0)
        ru, rb = (x-own)/ref, (x-background)/ref
        delta = ru-rb
        if local_error:
            advantage = rb.abs() - ru.abs()
            relative = advantage / (rb.abs() + ru.abs() + 1e-6)
            for key, value in zip(names, (advantage, relative)):
                stats = mei.cycle_statistics(value)
                # Keep signed average preference at each frequency, including its overall level.
                stats[:, :120] = value.mean(-1).flatten(1)
                data[key].append(stats.cpu().numpy())
        else:
            data['input256'].append(mei.pooled(h).cpu().numpy())
            data['cycle256'].append(mei.pooled(g.encoder(((own-xm)/xs).clamp(-1, 1))).cpu().numpy())
            for key, value in [('cycle_stats720',(own-xm)/xs),('personal',ru),('background',rb),('difference',delta)]:
                data[key].append(mei.cycle_statistics(value).cpu().numpy())
        scalar.append((rb.abs()-ru.abs()).mean((1,2,3)).cpu().numpy())
    own_rows = enroll[j].ravel()
    views = {'ACC': acc}
    features = {k: np.concatenate(samples) for k, samples in data.items()}
    if not local_error:
        features['joint_residual'] = np.column_stack([features[k] for k in ('personal','background','difference')])
    for key, z in features.items():
        z = base.replay.unit(StandardScaler().fit(z[own_rows]).transform(z))
        views[key] = np.column_stack((acc, .5*z))/np.sqrt(1.25)
    use = np.r_[cal, query]
    white = enroll[:,:,0].ravel()
    genuine = users[query] == owner
    negative_cal = users[cal] != owner

    def assess(scores, previous):
        c, q = np.split(scores, [len(cal)])
        threshold = np.nextafter(np.quantile(c[negative_cal], .95, method='higher'), np.inf)
        metric = base.replay.metrics(q, genuine, threshold)
        far, tar, _ = roc_curve(genuine, q)
        metric.update(frr_at_query_far5=float(1-tar[far<=.05].max()),
                      false_accept=int(((q>=threshold)&~genuine).sum()),
                      false_reject=int(((q<threshold)&genuine).sum()))
        errors = (q>=threshold) != genuine
        if previous is not None:
            metric.update(corrected_reject=int((previous&~errors&genuine).sum()),
                          new_reject=int((~previous&errors&genuine).sum()),
                          corrected_accept=int((previous&~errors&~genuine).sum()),
                          new_accept=int((~previous&errors&~genuine).sum()))
        return metric, errors

    results = {'white': {}, 'rbf': {}}
    for head in results:
        previous = None
        for key, values in views.items():
            if head == 'white':
                view = base.matched.pure.white_with_anchor(values[white], users[white], words[white], values)[0]
                scores = base.matched.score_owner(view,None,owner,base.WORDS,enroll,use,words)
            else:
                scores = np.empty(len(use))
                for w in base.WORDS:
                    fit = enroll[:,w].ravel()
                    mask = words[use] == w
                    svm = SVC(C=10,gamma='scale',class_weight='balanced').fit(values[fit],users[fit]==owner)
                    scores[mask] = svm.decision_function(values[use[mask]])
            results[head][key], errors = assess(scores, previous)
            if key == 'ACC':
                previous = errors
    results['response_scalar'], _ = assess(np.concatenate(scalar)[use], None)
    report = dict(owner=owner, words=40, checkpoint_sha256=hashes, results=results,
                  background=[u for u in cohort if u != owner], query_audio=False,
                  alpha=.5, match_policy='Q95 impostor calibration, same-word registration')
    tag = 'c0_local_error' if local_error else 'c0'
    if ten_users:
        tag += '_ten'
    if local_error:
        report.update(epsilon=1e-6, pooling='per-axis/bin signed mean, temporal spread and four centered segment means')
    base.replay.write(stage_a.OUT / f'u{owner:02}_{tag}_public.json',report)
    print(f'U{owner:02} C0 complete',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--owner',required=True,type=int,choices=range(1,11))
    p.add_argument('--local-error', action='store_true')
    p.add_argument('--ten-users', action='store_true')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--packed-input', type=Path)
    p.add_argument('--model-root', type=Path)
    args=p.parse_args()
    if args.owner not in stage_a.OWNERS and not args.ten_users:
        p.error('Owners U04–U10 require --ten-users')
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        stage_a.OUT.mkdir(parents=True, exist_ok=True)
        evaluate(args.owner, args.local_error, args.ten_users, args.device, args.packed_input, args.model_root)
