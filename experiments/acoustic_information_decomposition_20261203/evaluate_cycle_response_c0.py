"""C0 frozen personal/background residuals on the 40-word ACC-only protocol."""
import argparse
import hashlib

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
def evaluate(owner, local_error=False):
    ids, users, words, enroll, cal, query = base.protocol()
    assert not np.intersect1d(enroll, np.r_[cal, query]).size
    assert not np.intersect1d(cal, query).size
    acc = base.train_acc(ids, users, enroll)
    raw = mei.three_axis_acc(ids)
    ref = raw[enroll.ravel()].std((0, 2, 3), unbiased=False)[None, :, None, None]
    assert (ref > 0).all()
    models = []
    hashes = {}
    # Read only previously extracted registration spectral targets for the frozen Audio scale.
    with np.load(mei.OUT / 'enrollment_private.npz') as pack:
        reg_audio = torch.from_numpy(pack['audio'][:3])
        np.testing.assert_array_equal(pack['acc'][:3], raw[enroll[:3]].numpy())
    for u in stage_a.OWNERS:
        path = mei.OUT / f'u{u:02}_mei_private.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert (state['owner'], state['method'], state['steps']) == (u, 'mei', 2800)
        g, f = mei.Generator(3, 1).eval(), mei.Generator(1, 3).eval()
        g.load_state_dict(state['G'])
        f.load_state_dict(state['F'])
        x, a = raw[enroll[u-1].ravel()], reg_audio[u-1]
        axes = (0, 2, 3)
        models.append((g, f, x.mean(axes, keepdim=True), 3*x.std(axes, unbiased=False, keepdim=True),
                       a.mean(), 3*a.std(unbiased=False)))
        hashes[u] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert all((m[3] > 0).all() and m[5] > 0 for m in models)
    j = owner - 1
    g, _, xm, xs, am, ast = models[j]
    names = ('error_difference', 'normalized_error_difference') if local_error else (
        'input256', 'cycle256', 'cycle_stats720', 'personal', 'background', 'difference')
    data = {name: [] for name in names}
    scalar = []
    for x in raw.split(32):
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
                data[key].append(stats.numpy())
        else:
            data['input256'].append(mei.pooled(h).numpy())
            data['cycle256'].append(mei.pooled(g.encoder(((own-xm)/xs).clamp(-1, 1))).numpy())
            for key, value in [('cycle_stats720',(own-xm)/xs),('personal',ru),('background',rb),('difference',delta)]:
                data[key].append(mei.cycle_statistics(value).numpy())
        scalar.append((rb.abs()-ru.abs()).mean((1,2,3)).numpy())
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
                  background=[u for u in stage_a.OWNERS if u != owner], query_audio=False,
                  alpha=.5, match_policy='Q95 impostor calibration, same-word registration')
    tag = 'c0_local_error' if local_error else 'c0'
    if local_error:
        report.update(epsilon=1e-6, pooling='per-axis/bin signed mean, temporal spread and four centered segment means')
    base.replay.write(stage_a.OUT / f'u{owner:02}_{tag}_public.json',report)
    print(f'U{owner:02} C0 complete',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--owner',required=True,type=int,choices=stage_a.OWNERS)
    p.add_argument('--local-error', action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        evaluate(args.owner, args.local_error)
