"""Fixed registration-only acoustic anchor on historical word folds."""
import json

import numpy as np

from context import CACHE, FOLDS, ROOT, SOURCE, base, sha
from evaluate import metrics
from verify import independent_metrics
from statistics import paired

OUT = ROOT / 'outputs/vr261201_audio_prediction_revisit/enrollment_anchor'
PRIVATE = ROOT / 'outputs/vr261119_10x40_raw_acc/prediction_revisit_20261201/enrollment_anchor'
PREDICTIONS = PRIVATE.parent
GROUPS = ['ACC192', 'prediction_only', 'correct_registration_audio', 'other_user_registration_audio']
SEEDS = [42, 43, 44]


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-12)


def scores(query, templates):
    cosine = np.einsum('nd,ud->nu', query, templates, optimize=False)
    other = np.stack([np.delete(cosine, uid, axis=1).max(1) for uid in range(10)], axis=1)
    return {'cosine': cosine, 'margin': cosine - other}


def anchors(predicted, audio, mask, permutation):
    original = predicted.mean(1)
    count = np.linalg.norm(original, axis=1, keepdims=True)
    output = []
    for donor in [np.arange(10), permutation]:
        obs = np.where(mask[..., None], audio[donor], predicted)
        mixed = 0.75 * original + 0.25 * obs.mean(1)
        # Magnitude is inherited from the original prediction template.
        direction = np.where(np.linalg.norm(mixed, axis=1, keepdims=True) > 1e-12, unit(mixed), unit(original))
        output.append(direction * count)
    return output


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        seeds=SEEDS, folds=FOLDS, words_per_role={'register': 2, 'calibrate': 1, 'query': 1},
        windows_per_registration_word=2, source_branch='original P3', gamma=0.5, audio_registration_weight=0.25,
        acoustic_template_magnitude_preserved=True, same_word_global_derangement_per_task=True,
        shared_audio_availability_mask=True, threshold='midpoint genuine calibration Q10 and impostor calibration Q95',
        selection='one fixed candidate on historical training-word audit, no model or weight selection',
        query_audio_rows=0, calibration_audio_rows=0, formal_query_rows=0,
    )
    lock = OUT / 'protocol_public.json'
    contents = json.dumps(protocol, indent=2)
    if lock.exists():
        assert lock.read_text(encoding='utf-8') == contents
    else:
        lock.write_text(contents, encoding='utf-8')
    data = np.load(SOURCE / 'acc_private.npz')
    ref = np.load(CACHE / 'reference_embeddings_private.npz')
    idx = ref['indices']
    user, word = data['user'][idx], data['word'][idx]
    reference = ref['embeddings'].astype('float64')
    audio_path = CACHE / 'acoustic_features_private.npz'
    meta = np.load(audio_path)
    assert len(idx) == 621 and np.array_equal(meta['indices'], idx)
    tasks, payload, registration = [], {}, []
    for fold, held in enumerate(FOLDS):
        for rotation in range(4):
            regwords = [held[(rotation + 2) % 4], held[(rotation + 3) % 4]]
            reg = np.array([[i for w in regwords for i in np.flatnonzero((user == uid) & (word == w))[:2]] for uid in range(1, 11)])
            cal, query = np.flatnonzero(word == held[(rotation + 1) % 4]), np.flatnonzero(word == held[rotation])
            assert reg.shape == (10, 4) and len(np.unique(reg)) == 40
            assert not np.isin(reg, cal).any() and not np.isin(reg, query).any() and not np.isin(cal, query).any()
            order, inverse = np.unique(reg.ravel(), return_inverse=True)
            audio = base.selected_rows(audio_path, 'features', order)[inverse].reshape(10, 4, 39)
            valid = base.selected_rows(audio_path, 'valid', order)[inverse].reshape(10, 4)
            permutation = np.roll(np.arange(10), 1 + (4 * fold + rotation) % 9)
            assert np.all(permutation != np.arange(10)) and np.array_equal(word[reg], word[reg[permutation]])
            mask = valid & valid[permutation]
            registration.append(dict(fold=fold, rotation=rotation, registration_words=regwords, query_word=held[rotation], audio_rows=40, common_valid_rows=int(mask.sum())))
            for seed in SEEDS:
                source = PREDICTIONS / f'seed{seed}'
                predictions = np.load(source / f'predictions_fold{fold}_private.npz')
                target = np.load(source / f'targets_fold{fold}_private.npz')
                assert np.array_equal(predictions['indices'], idx)
                assert np.array_equal(target['train_indices'], idx[~np.isin(word, held)])
                scaled = unit(np.where(valid[..., None], (audio - target['mean']) / target['std'], 0).astype('float32').astype('float64'))
                pred = unit(predictions['P3'])
                acc = reference[fold]
                fused = unit(np.concatenate([acc, 0.5 * pred], axis=1))
                acc_mean, acoustic_mean = acc[reg].mean(1), pred[reg].mean(1)
                correct, wrong = anchors(pred[reg], scaled, mask, permutation)
                templates = [unit(acc_mean), unit(fused[reg].mean(1)), *[unit(np.concatenate([acc_mean, 0.5 * branch], axis=1)) for branch in [correct, wrong]]]
                assert np.allclose(templates[1], unit(np.concatenate([acc_mean, 0.5 * acoustic_mean], axis=1)), atol=1e-7)
                for group, template in zip(GROUPS, templates):
                    key = f'{seed}_{fold}_{rotation}_{group}'
                    embeddings = acc if group == 'ACC192' else fused
                    for backend, value in scores(embeddings[cal], template).items():
                        payload[key + '_' + backend] = np.array([
                            (np.quantile(value[user[cal] == uid, uid - 1], .1) + np.quantile(value[user[cal] != uid, uid - 1], .95)) / 2
                            for uid in range(1, 11)])
                    tasks.append((seed, fold, rotation, group, query, embeddings, template))
    threshold_file = PRIVATE / 'thresholds_private.npz'
    np.savez_compressed(threshold_file, **payload)
    (OUT / 'threshold_lock_public.json').write_text(json.dumps(dict(sha256=sha(threshold_file), threshold_count=sum(t.size for t in payload.values()), query_scores_before_lock=0), indent=2), encoding='utf-8')
    rows = []
    max_error = 0.
    for seed, fold, rotation, group, query, embeddings, template in tasks:
        for backend, value in scores(embeddings[query], template).items():
            tau = payload[f'{seed}_{fold}_{rotation}_{group}_{backend}']
            for uid in range(1, 11):
                labels = user[query] == uid
                measured = metrics(labels, value[:, uid - 1], tau[uid - 1])
                expected = independent_metrics(labels, value[:, uid - 1], tau[uid - 1])
                max_error = max(max_error, *(abs(expected[k] - measured[k]) for k in expected))
                rows.append(dict(seed=seed, fold=fold, word=FOLDS[fold][rotation], user=uid, group=group, backend=backend, **measured))
    assert max_error < 1e-10
    keys = ['EER', 'HTER', 'FAR', 'FRR', 'AUC']
    summary = []
    for backend in ['cosine', 'margin']:
        for group in GROUPS:
            group_rows = [row for row in rows if row['group'] == group and row['backend'] == backend]
            summary.append(dict(group=group, backend=backend, **{k: float(np.mean([r[k] for r in group_rows])) for k in keys}))
    old = json.loads((OUT.parent / 'summary_public.json').read_text(encoding='utf-8'))
    for feature, group in [('ACC192', 'ACC192'), ('P3_fusion', 'prediction_only')]:
        old_row = next(row for row in old['summary'] if row['feature'] == feature)
        actual = next(row for row in summary if row['group'] == group and row['backend'] == 'margin')
        assert all(abs(old_row[k] - actual[k]) < 1e-12 for k in keys)
    result = dict(summary=summary, per_user_word_seed=rows, registration_audio_roles=registration, independent_metric_max_error=max_error,
                  comparisons=paired(rows, 'group', 'correct_registration_audio', ['prediction_only', 'other_user_registration_audio'], keys, 'margin'))
    (OUT / 'results_public.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
    print(json.dumps([row for row in summary if row['backend'] == 'margin'], indent=2))


if __name__ == '__main__':
    run()
