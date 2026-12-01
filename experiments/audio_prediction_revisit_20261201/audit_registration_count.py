"""Follow-up: hold the two registration words fixed and vary repeat count."""
import json
import numpy as np

from audit_registration_weights import CACHE, FOLDS, OUT, PRIVATE, SEEDS, SOURCE, scores, unit
from evaluate import metrics
from statistics import paired
from verify import independent_metrics


def run():
    data = np.load(SOURCE / 'acc_private.npz')
    archive = np.load(CACHE / 'reference_embeddings_private.npz')
    indices = archive['indices']
    users, words = data['user'][indices], data['word'][indices]
    reference = archive['embeddings'].astype(float)
    tasks = []
    protocol = dict(K=[4, 6, 8], registration_words=2, windows='first K/2 per word', weight='equal',
                    calibration='same pooled Q95 rule as registration weights',
                    scope='separate exploratory follow-up motivated by near-chance utility ranking',
                    query_audio_reads=0, registration_audio_reads=0, formal_913=False)
    (OUT / 'count_protocol_public.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    for seed in SEEDS:
        for fold, held in enumerate(FOLDS):
            archive = np.load(PRIVATE / f'seed{seed}' / f'predictions_fold{fold}_private.npz')
            assert np.array_equal(archive['indices'], indices)
            acc = reference[fold]
            fused = unit(np.concatenate([acc, .5 * unit(archive['P3'])], 1))
            for rotation in range(4):
                regwords = [held[(rotation + 2) % 4], held[(rotation + 3) % 4]]
                reg = np.array([[np.flatnonzero((users == uid) & (words == word))[:4] for word in regwords] for uid in range(1, 11)])
                cal = np.flatnonzero(words == held[(rotation + 1) % 4])
                query = np.flatnonzero(words == held[rotation])
                assert reg.shape == (10, 2, 4) and not np.isin(reg, np.r_[cal, query]).any()
                for count in [2, 3, 4]:
                    for arm, z in [('ACC', acc), ('P3', fused)]:
                        template = unit(z[reg[:, :, :count]].mean((1, 2)))
                        cal_scores = scores(z[cal], template)['margin']
                        negatives = cal_scores[users[cal, None] != np.arange(1, 11)]
                        threshold = float(np.nextafter(np.quantile(negatives, .95, method='higher'), np.inf))
                        tasks.append((seed, fold, arm, count * 2, z, template, query, threshold))
    threshold_file = PRIVATE / 'registration_count_thresholds_private.npz'
    np.savez_compressed(threshold_file, values=np.array([t[-1] for t in tasks]))
    from audit_enrollment_anchor import sha
    (OUT / 'count_threshold_lock_public.json').write_text(json.dumps(dict(sha256=sha(threshold_file), thresholds=len(tasks), query_scores_before_lock=0), indent=2), encoding='utf-8')
    rows = []
    error = 0.
    for seed, fold, arm, K, z, template, query, threshold in tasks:
        value = scores(z[query], template)['margin']
        for uid in range(1, 11):
            labels = users[query] == uid
            row = metrics(labels, value[:, uid - 1], threshold)
            expected = independent_metrics(labels, value[:, uid - 1], threshold)
            error = max(error, *(abs(row[k] - expected[k]) for k in expected))
            rows.append(dict(seed=seed, fold=fold, word=int(words[query][0]), user=uid, arm=arm, K=K, **row))
    assert error < 1e-10
    keys = ['EER', 'HTER', 'FAR', 'FRR', 'AUC']
    summary, comparisons = [], []
    previous = json.loads((OUT / 'results_public.json').read_text(encoding='utf-8'))
    for arm in ['ACC', 'P3']:
        armrows = [r for r in rows if r['arm'] == arm]
        for K in [4, 6, 8]:
            row = dict(arm=arm, K=K, **{k: float(np.mean([r[k] for r in armrows if r['K'] == K])) for k in keys})
            if K in [4, 6]:
                old = next(r for r in previous['summary'] if r['K'] == K and r['group'] == arm + '_equal')
                assert all(abs(row[k] - old[k]) < 1e-12 for k in keys)
            summary.append(row)
        comparisons.extend(dict(arm=arm, **r) for r in paired([dict(r, count=str(r['K'])) for r in armrows], 'count', '8', ['6', '4'], keys))
    (OUT / 'count_results_public.json').write_text(json.dumps(dict(summary=summary, per_user_word_seed=rows, comparisons=comparisons, replay_max_error=error), separators=(',', ':')), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
