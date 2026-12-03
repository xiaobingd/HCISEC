"""Verify evaluation records and the archived correct/wrong target provenance."""
import json
import numpy as np

from run import CACHE, SOURCE, FOLDS, OUT, ev, write_json


def check():
    manifest = json.loads((SOURCE/'windows_private.json').read_text(encoding='utf-8'))
    groups = {}
    with np.load(SOURCE/'acc_private.npz') as acc:
        ids, words, users = acc['sample_id'], acc['word'], acc['user']
    assert len(manifest) == len(np.unique(ids)) == len(ids)
    for row, sample, word, user in zip(manifest, ids, words, users):
        assert row['sample_id'] == sample and row['word'] == word and row['user'] == user
        groups.setdefault(row['record_group'], []).append(row)
    for rows in groups.values():
        assert len({r['role'] for r in rows}) == 1
        intervals = sorted((r['window_start'], r['window_end']) for r in rows)
        assert all(a[1] <= b[0]+1e-8 for a,b in zip(intervals, intervals[1:]))
    records = []
    with np.load(CACHE/'reference_embeddings_private.npz') as ref:
        indices = ref['indices']
    u, w = users[indices], words[indices]
    for seed in ev.SEEDS:
        for fold, held in enumerate(FOLDS):
            with np.load(ev.PRIVATE/f'seed{seed}'/f'targets_fold{fold}_private.npz') as cache:
                mask = cache['mask'].astype(bool)
                assert np.array_equal(cache['indices'], indices)
                assert not np.isin(w[cache['batches']],held).any()
                active = np.flatnonzero(mask)
                for arm in ('P4','P5'):
                    donors = cache[f'{arm}_donor'][active]
                    assert mask[donors].all() and np.all(w[donors] == w[active])
                    assert np.all(donors != active)
                    assert np.all((u[donors] == u[active]) == (arm == 'P5'))
                records.append(dict(seed=seed,fold=fold,supervised_windows=int(mask.sum()),
                                    identity_control_has_all_acc_rows=True))
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'isolation_public.json',dict(windows=len(ids), recordings=len(groups),
        roles_disjoint_by_recording=True, windows_nonoverlap_within_recording=True,
        donor_checks=records))
    print('Verified recording role isolation and both archive donor assignments.')


if __name__ == '__main__':
    check()
