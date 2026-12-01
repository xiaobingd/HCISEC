"""Cross-word nuisance directions and identity prototypes for a registered, known cohort."""
import json

import numpy as np

from context import CACHE, FOLDS, OPT, SOURCE, sha
from evaluate import metrics
from evaluate_word_transfer import ARMS, USERS, cos, margin, unit
from statistics import paired
from verify import independent_metrics

METHODS = ('centroid', 'whiten', 'train_anchor', 'whiten_anchor')
POLICIES = ('far5', 'balanced10')
FIELDS = ('EER', 'FAR', 'FRR', 'HTER', 'AUC')


def design():
    return dict(
        data='known identities, all ten; all four arms as controls; one ACC query; no evaluation Audio',
        variants=list(METHODS), policies=list(POLICIES),
        fit='each fold uses only its four encoder-held training words; word-by-user means give equal weight to every word and person',
        whiten='within-user covariance of four word means; shrink 50% to isotropic, apply inverse square root before cosine',
        train_anchor='equal directional weight for enrollment centroid and same-identity word-balanced training centroid; uses identity-labelled offline reference data in addition to K enrollment',
        far5='original pooled impostor higher Q95 on separate calibration, accept equality to nextafter(cut,+inf)',
        balanced10='independent alternative: minimize max(macro FAR, macro FRR) on calibration, then HTER, then FAR; both actual evaluation rates must be <10%',
        selection='each policy on P3 only: far5 candidates must reach FAR<=5% and FRR<10%, or improve both metrics over original far5. Balanced10 candidates must reach both <10%. Both policies require EER<=original+0.15pp. Prefer reaching goal then least HTER then listed order.',
        formal='always replay original far5; only development-selected configurations proceed, including audio mismatch and pure ACC controls; no query tuning')


def training_spaces(private, arm, folds, *, with_word_centers=False):
    with np.load(SOURCE/'acc_private.npz') as source, np.load(CACHE/'reference_embeddings_private.npz') as ref:
        indices = ref['indices']
        users, words = source['user'][indices], source['word'][indices]
        assert np.array_equal(indices, np.flatnonzero(np.isin(source['word'], OPT)))
        refs = ref['embeddings']
    spaces, word_centers = {}, {}
    assert len({seed for _,seed in folds}) == 1
    for (fold, seed), eval_z in folds.items():
        assert seed in (42,43,44)
        z = refs[fold].astype(float)
        if arm != 'ACC':
            with np.load(private/f'seed{seed}'/f'predictions_fold{fold}_private.npz') as pred:
                assert np.array_equal(pred['indices'], indices)
                z = unit(np.concatenate([z, .5*unit(pred[arm])], axis=1))
        held = FOLDS[fold]
        cells = [[z[(users == uid) & (words == w)] for w in held] for uid in USERS]
        assert all(len(cell) for user_cells in cells for cell in user_cells)
        means = np.array([[cell.mean(0) for cell in user_cells] for user_cells in cells])
        residuals = (means - means.mean(1, keepdims=True)).reshape(-1, z.shape[1])
        # The isotropic scaling factor cancels in cosine. This form needs only a thin SVD.
        _, s, axes = np.linalg.svd(residuals, full_matrices=False)
        average = (s*s).sum()/z.shape[1]
        assert average > 0
        correction = (1/np.sqrt(1+s*s/average) - 1)[:, None] * axes

        def transform(x):
            return unit(x + (x @ axes.T) @ correction)

        raw_anchor = unit(means.mean(1))
        white_means = np.array([[transform(cell).mean(0) for cell in user_cells]
                                for user_cells in cells])
        white_anchor = unit(white_means.mean(1))
        if with_word_centers:
            word_centers[fold] = white_means
        spaces[fold] = (eval_z, transform(eval_z), raw_anchor, white_anchor)
    return (spaces, word_centers) if with_word_centers else spaces


def trial_scores(spaces, method, reg, index):
    components = []
    for raw, white, raw_anchor, white_anchor in spaces.values():
        z, anchor = (white, white_anchor) if method in ('whiten', 'whiten_anchor') else (raw, raw_anchor)
        prototype = unit(z[reg].mean(1))
        if method in ('train_anchor', 'whiten_anchor'):
            prototype = unit(prototype + anchor)
        components.append(cos(z[index], prototype))
    return margin(np.mean(components, axis=0))


def threshold(scores, users, policy):
    truth = users[:, None] == USERS
    if policy == 'far5':
        return float(np.nextafter(np.quantile(scores[~truth], .95, method='higher'), np.inf))
    # Sum equal-user error weights in descending score order. Only evaluate whole tie groups.
    pos = truth / (len(USERS) * truth.sum(axis=0))
    neg = (~truth) / (len(USERS) * (~truth).sum(axis=0))
    s = scores.ravel()
    order = np.argsort(-s, kind='stable')
    end = np.flatnonzero(np.r_[np.diff(s[order]) != 0, True])
    cuts = np.r_[np.nextafter(s.max(), np.inf), s[order][end]]
    far = np.r_[0., np.cumsum(neg.ravel()[order])[end]]
    frr = np.r_[1., 1-np.cumsum(pos.ravel()[order])[end]]
    key = np.round(np.stack([far, (frr+far)/2, np.maximum(frr,far)]), 12)
    return float(cuts[np.lexsort(key)[0]])


def aggregate(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in FIELDS}


def registration_sensitivity(out, private, spaces, formal, users, words, winner):
    """Paired re-enrollments on the same four words and unchanged queries; never select a draw."""
    _, original, cal, query = formal
    enroll_words = np.unique(words[original])
    assert len(enroll_words) == 4 and original.shape == (10, 12)
    assert not np.isin(enroll_words, words[np.r_[cal,query]]).any()
    groups = [[np.flatnonzero((users == uid) & (words == word)) for word in enroll_words] for uid in USERS]
    rng = np.random.default_rng(261202)
    configs = [('P3','centroid'), ('P3',winner), ('ACC',winner)]
    plans, locks = [], {}
    for draw in range(32):
        reg = np.array([np.concatenate([rng.choice(g,3,replace=False) for g in row]) for row in groups])
        assert reg.shape == original.shape and len(np.unique(reg)) == reg.size
        assert np.all(users[reg] == USERS[:,None])
        for arm,method in configs:
            cut = threshold(trial_scores(spaces[arm],method,reg,cal),users[cal],'far5')
            locks[f'{draw}_{arm}_{method}'] = cut
            plans.append((draw,arm,method,reg,cut))
    path = private/'operating_target_registration_draws_private.npz'
    np.savez_compressed(path, **locks)
    draws, per_user = [], []
    for draw,arm,method,reg,cut in plans:
        s = trial_scores(spaces[arm],method,reg,query)
        rows = [independent_metrics(users[query]==uid, s[:,i], cut) for i,uid in enumerate(USERS)]
        draws.append(dict(draw=draw,arm=arm,method=method,**aggregate(rows)))
        per_user.extend(dict(user=int(uid),arm=arm,method=method,**r) for uid,r in zip(USERS,rows))
    by_model, by_user = [], []
    for arm,method in configs:
        rows = [r for r in draws if (r['arm'],r['method'])==(arm,method)]
        by_model.append(dict(arm=arm,method=method,mean=aggregate(rows),
                             ranges={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in FIELDS},
                             goal_draws=sum(r['FAR']<=.05 and r['FRR']<.10 for r in rows),
                             frr_under10_draws=sum(r['FRR']<.10 for r in rows)))
        for uid in USERS:
            rows_u = [r for r in per_user if (r['arm'],r['method'],r['user'])==(arm,method,uid)]
            by_user.append(dict(arm=arm,method=method,user=int(uid),**aggregate(rows_u)))
    report = dict(protocol='follow-up sensitivity after original result; no reselection; 32 shared seeded draws, three per each original registration word; new calibration per draw; all queries fixed',
                  seed=261202, threshold_lock_sha256=sha(path), summary=by_model, per_user_draw_mean=by_user, draws=draws)
    (out/'registration_sensitivity_public.json').write_text(json.dumps(report,separators=(',',':')),encoding='utf-8')
    print('REGISTRATION_SENSITIVITY',json.dumps(by_model),flush=True)


def run_study(out, private, models, tasks, users, words, roles, provenance):
    spaces = {arm: training_spaces(private, arm, folds) for arm, folds in models.items()}
    all_rows, all_summaries, pairs, confusion = [], [], [], []
    max_error = 0.

    def evaluate_phase(phase_tasks, configurations, phase):
        nonlocal max_error
        locks, plans = {}, []
        for task, reg, cal, query in phase_tasks:
            assert not np.isin(words[cal], words[query]).any()
            assert not np.isin(words[reg], np.r_[words[cal], words[query], OPT]).any()
            for arm, method, policy in configurations:
                s = trial_scores(spaces[arm], method, reg, cal)
                cut = threshold(s, users[cal], policy)
                locks[f'{task}_{arm}_{method}_{policy}'] = cut
                plans.append((task, reg, query, arm, method, policy, cut))
        lockfile = private/f'operating_targets_{phase}_private.npz'
        np.savez_compressed(lockfile, **locks)
        (out/f'{phase}_lock_public.json').write_text(json.dumps(dict(count=len(locks),sha256=sha(lockfile))), encoding='utf-8')
        rows = []
        for task, reg, q, arm, method, policy, cut in plans:
            s = trial_scores(spaces[arm], method, reg, q)
            if arm == 'P3' and policy == 'far5':
                for uid in USERS:
                    rejected = s[(users[q]==uid) & (s[:,uid-1]<cut)].copy()
                    own = rejected[:,uid-1].copy()
                    rejected[:,uid-1] = -np.inf
                    rivals = rejected.argmax(1)
                    higher = rejected[np.arange(len(rejected)),rivals] > own
                    confusion.append(dict(task=task,method=method,user=int(uid),rejected=len(own),
                                          strictly_higher_rival=np.bincount(rivals[higher],minlength=len(USERS)).tolist(),
                                          tied_or_own_first=int((~higher).sum())))
            subsets = {phase: np.ones(len(q), bool)}
            if phase == 'formal':
                subsets.update({label: np.isin(words[q], ws) for label, ws in roles.items()})
            for section, mask in subsets.items():
                for j, uid in enumerate(USERS):
                    truth, values = users[q[mask]] == uid, s[mask,j]
                    m = metrics(truth, values, cut)
                    expected = independent_metrics(truth, values, cut)
                    max_error = max(max_error, *(abs(m[k]-v) for k,v in expected.items()))
                    rows.append(dict(task=task, section=section, arm=arm, method=method, policy=policy,
                                     user=int(uid), **m))
        all_rows.extend(rows)
        summaries = []
        for section in sorted({r['section'] for r in rows}):
            for arm, method, policy in configurations:
                group = [r for r in rows if (r['section'],r['arm'],r['method'],r['policy']) == (section,arm,method,policy)]
                summaries.append(dict(section=section, arm=arm, method=method, policy=policy, **aggregate(group)))
        all_summaries.extend(summaries)
        return summaries

    dev = evaluate_phase(tasks[:-1], [('P3',m,p) for m in METHODS for p in POLICIES], 'dev')
    baseline = next(r for r in dev if r['method']=='centroid' and r['policy']=='far5')
    hist = json.loads((out.parent/'rank_calibration_3member/development_selection_public.json').read_text())
    assert max(abs(hist['development']['centroid'][k]-baseline[k]) for k in ('FAR','FRR','EER')) < 1e-10
    selected = []
    for policy in POLICIES:
        def goal(r):
            cap = r['FAR'] <= .05 if policy == 'far5' else r['FAR'] < .10
            return cap and r['FRR'] < .10
        ranked = [r for r in dev if r['policy']==policy and r['EER']<=baseline['EER']+.0015
                  and (goal(r) or (policy=='far5' and r['FAR']<baseline['FAR'] and r['FRR']<baseline['FRR']))]
        if ranked:
            best = min(ranked, key=lambda r: (not goal(r), r['HTER']))
            selected.append((best['method'],policy))
    selection = dict(selected=selected, development=dev)
    (out/'development_selection_public.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    print('DEV_SELECTION', selected, flush=True)
    configs = list(dict.fromkeys([('P3','centroid','far5')] + [(arm,m,p) for m,p in selected for arm in ARMS]))
    evaluate_phase(tasks[-1:], configs, 'formal')
    old = json.loads((out.parent/'rank_calibration_3member/results_public.json').read_text())
    prior = next(r for r in old['formal_summary'] if (r['section'],r['arm'],r['variant'])==('formal_all','P3','centroid'))
    replay = next(r for r in all_summaries if (r['section'],r['arm'],r['method'],r['policy'])==('formal','P3','centroid','far5'))
    assert max(abs(prior[k]-replay[k]) for k in ('EER','FAR','FRR','HTER')) < 1e-10
    for method,policy in selected:
        group = [r for r in all_rows if r['section']=='formal' and (r['method'],r['policy'])==(method,policy)]
        pairs.extend(dict(method=method, policy=policy, **r) for r in paired(group,'arm','P3',['ACC','P4','P5'],FIELDS))
        if (method,policy) != ('centroid','far5'):
            comparison = [dict(r, variant='candidate' if (r['method'],r['policy'])==(method,policy) else 'original')
                          for r in all_rows if r['section']=='formal' and r['arm']=='P3'
                          and (r['method'],r['policy']) in [(method,policy),('centroid','far5')]]
            pairs.extend(dict(method=method, policy=policy, **r) for r in paired(comparison,'variant','candidate',['original'],FIELDS))
    assert max_error < 1e-10
    result = dict(summary=all_summaries, selected=selected, per_user=all_rows, paired=pairs,
                  provenance=provenance, independent_replay_error=max_error, rejected_rival_counts=confusion)
    (out/'results_public.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print('FORMAL', json.dumps([r for r in all_summaries if r['section']=='formal']), flush=True)
    strict_winner = next((m for m,p in selected if p=='far5' and m!='centroid'),None)
    if strict_winner:
        registration_sensitivity(out,private,spaces,tasks[-1],users,words,strict_winner)
