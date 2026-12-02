"""Cross-word privileged supervision for difficult genuine ACC recordings."""
import numpy as np
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import evaluate_word_transfer as ev
from acoustic_state_geometry import prototypes
from context import ROOT, SOURCE, CACHE, OPT, DEV, FOLDS
from coverage_confirmation import tail_summary
from matched_k12_coverage import write_json
from operating_targets import FIELDS, training_spaces, threshold
from statistics import paired
from verify import independent_metrics


OUT = ROOT / 'outputs/vr261202_acoustic_hard_positive'
RULES = ('dual', 'uniform', 'acc', 'audio', 'repeat', 'other')


def word_evidence(z, users, words, valid):
    """Cross-word target-versus-rival score for every potential label, including controls."""
    evidence = np.zeros((len(z), len(ev.USERS)))
    for word in np.unique(words):
        support = valid & (words != word)
        query = valid & (words == word)
        mean = z[support].mean(0)
        scale = np.maximum(z[support].std(0), 1e-5)
        features = ev.unit((z - mean) / scale)
        centers = []
        for uid in ev.USERS:
            cells = [features[support & (users == uid) & (words == v)]
                     for v in np.unique(words[support])]
            assert all(len(cell) for cell in cells)
            centers.append(np.mean([cell.mean(0) for cell in cells], axis=0))
        evidence[query] = ev.margin(features[query] @ ev.unit(np.stack(centers)).T)
    return evidence


def donor_indices(users, words):
    same = np.arange(len(users))
    other = same.copy()
    rng = np.random.default_rng(261202)
    for word in np.unique(words):
        order = rng.permutation(ev.USERS)
        for uid, donor in zip(order, np.roll(order, 1)):
            own = rng.permutation(np.flatnonzero((users == uid) & (words == word)))
            pool = rng.permutation(np.flatnonzero((users == donor) & (words == word)))
            same[own] = np.roll(own, 1)
            other[own] = np.resize(pool, len(own))
    assert np.all(users[other] != users) and np.array_equal(words[same], words)
    assert np.array_equal(words[other], words)
    return same, other


def training_weights(z, measured, valid, users, words):
    n = len(z)
    idx = np.arange(n)
    actual = users.astype(int) - 1
    acc = word_evidence(z, users, words, np.ones(n, dtype=bool))[idx, actual]
    audio = word_evidence(measured, users, words, valid)
    same, other = donor_indices(users, words)
    reliable = valid & valid[same] & valid[other] & (same != idx)
    signals = {'acc': acc, 'audio': audio[idx, actual],
               'repeat': audio[same, actual], 'other': audio[other, actual]}
    weights = {key: np.ones(n) for key in ('uniform', *signals)}
    for word in np.unique(words):
        selected = (words == word) & reliable
        count = selected.sum()
        assert count > 0
        # Quantiles are within the current training word, avoiding word-level weighting.
        difficulty = (count + .5 - rankdata(acc[selected])) / count
        for key, signal in signals.items():
            confidence = (rankdata(signal[selected]) - .5) / count
            weights[key][selected] += 4 * difficulty * confidence
    for values in weights.values():
        for uid in ev.USERS:
            for word in np.unique(words):
                cell = (users == uid) & (words == word)
                values[cell] /= values[cell].sum()
        values *= n / (len(ev.USERS) * len(np.unique(words)))
    return weights, int(reliable.sum())


def ridge(z, users, weight):
    targets = (users[:, None] == ev.USERS).astype(float)
    prior = np.average(targets, axis=0, weights=weight)
    center = np.average(z, axis=0, weights=weight)
    x = z - center
    coef = np.linalg.solve(x.T @ (weight[:, None] * x) + np.eye(z.shape[1]),
                           x.T @ (weight[:, None] * (targets - prior)))
    return coef, prior - center @ coef


def experiment(out, private, models, tasks, u, w, roles, provenance, ii, confirmation=False):
    OUT.mkdir(exist_ok=True)
    protocol = dict(registration_words=[20,21,22,35], K=12, reference_seed=42, folds=FOLDS,
        primary='closed ten known users, frozen pure ACC 192 encoder, query and enrollment only ACC',
        design='same class- and word-balanced ridge (penalty 1) on held training words for all arms; matched same capacity, uniform / ACC-only / matched Audio / same-user same-word different window of the recording / other-user same-word',
        rule='1 + 4 * within-word ACC difficulty percentile * teacher cross-word identity margin percentile; all controls share valid mask, all training examples retained. Normalize weights within identity and word; evaluate each training word against prototypes of other three',
        scoring='equal average original dual gallery and ridge output before computing rival margin. Equal score weights fixed before evaluation. Original dual alone also replayed',
        selection='Audio must strictly improve EER FAR FRR HTER and AUC over both original pure ACC and identically trained ACC weighting; HTER also below uniform and both shuffled Audio. Only then evaluate same rules on 647 historical windows. Fixed Q95 pooled impostor calibration; development 4 rotations, 197 queries, seed42 reference repeated exactly',
        audio='39 measured training-only descriptors; never read development, calibration, enrollment or query Audio')
    write_json(OUT/'protocol_public.json',protocol)
    with np.load(CACHE/'reference_embeddings_private.npz') as ref, np.load(CACHE/'acoustic_features_private.npz') as sound, np.load(SOURCE/'acc_private.npz') as data:
        indices = ref['indices']
        assert np.array_equal(indices, sound['indices']) and np.array_equal(indices, np.flatnonzero(np.isin(data['word'],OPT)))
        assert not np.isin(ii,indices).any()
        tu,tw = data['user'][indices], data['word'][indices]
        reference, acoustic, valid = ref['embeddings'], sound['features'], sound['valid'].astype(bool)
    valid &= np.isfinite(acoustic).all(1)
    assert valid.any()
    reg = np.array([[i for word in protocol['registration_words'] for i in np.flatnonzero((u==uid)&(w==word))[:3]] for uid in ev.USERS])
    assert reg.shape == (10,12) and len(np.unique(reg)) == 120
    stacked = {(f,42):np.vstack([models['ACC'][f,42],reference[f]]) for f in range(3)}
    spaces = training_spaces(private,'ACC',stacked)
    trained = []
    coverage = []
    for f,(_,white,_,anchor) in spaces.items():
        fit = np.isin(tw,FOLDS[f])
        train = white[len(u):][fit]
        weights,n = training_weights(reference[f][fit],acoustic[fit],valid[fit],tu[fit],tw[fit])
        heads = {key:ridge(train,tu[fit],val) for key,val in weights.items()}
        coverage.append(dict(fold=f,total=int(fit.sum()),eligible=n))
        trained.append((white[:len(u)],prototypes(white[:len(u)],anchor,reg),heads))

    def scores(query, rule):
        values = []
        for z, templates, heads in trained:
            q = z[query]
            base = np.einsum('nd,ukd->nuk',q,templates).max(2)
            if rule != 'dual':
                coef, bias = heads[rule]
                base = .5*(base + q @ coef + bias)
            values.append(base)
        return ev.margin(np.mean(values,axis=0))

    rows = []
    def evaluate(splits,stage):
        result = {}
        for rule in RULES:
            group = []
            for label,cal,query in splits:
                assert not set(w[cal])&set(w[query]) and not set(w[reg].ravel())&set(w[np.r_[cal,query]])
                cutoff = threshold(scores(cal,rule),u[cal],'far5')
                s = scores(query,rule)
                for j,uid in enumerate(ev.USERS):
                    group.append(dict(user=int(uid),rule=rule,stage=stage,task=label,**independent_metrics(u[query]==uid,s[:,j],cutoff)))
            rows.extend(group)
            result[rule] = tail_summary(group)
        return result

    dev = [(str(k),np.flatnonzero(np.isin(w,[v for v in DEV if v!=k])),np.flatnonzero(w==k)) for k in DEV]
    assert sum(len(q) for _,_,q in dev) == 197
    development = evaluate(dev,'development')
    def beats(key):
        a,b = development['audio'],development[key]
        return all(a[k]<b[k] for k in ('FAR','FRR','HTER','EER')) and a['AUC']>b['AUC']
    passed = all(beats(key) for key in ('dual','acc')) and all(development['audio']['HTER']<development[key]['HTER'] for key in ('uniform','repeat','other'))
    write_json(OUT/'dev_selection_public.json',dict(passed=passed,development=development))
    historical = {}
    if passed:
        _,_,cal,q = tasks[-1]
        q = q[~np.isin(w[q],[3,9,35,36])]
        assert len(q)==647 and len(cal)==233
        historical=evaluate([('historical',cal,q)],'historical')
    checks = []
    for stage in sorted({r['stage'] for r in rows}):
        checks.extend(dict(stage=stage,**r) for r in paired([r for r in rows if r['stage']==stage],
                      'rule','audio',[k for k in RULES if k!='audio'],FIELDS))
    write_json(OUT/'results_public.json',dict(development=development,historical=historical,passed=passed,coverage=coverage,
               seed_note='All references are the same frozen seed42 models, deterministic backend; one measured outcome per fold and person.',
               per_user_word=rows,paired=checks))
    print('DEVELOPMENT', development, 'PASSED', passed,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        ev.run(coverage_confirmation=True,coverage_runner=experiment)
