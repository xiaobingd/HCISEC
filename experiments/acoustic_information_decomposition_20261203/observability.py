"""Offline acoustic observability on held training words, using the archived P3/P4/P5."""
import numpy as np

from run import (CACHE, OUT, FOLDS, SOURCE, decompose, ev, write_json)


def profile(x, users, words):
    centers = np.array([[x[(users == u) & (words == w)].mean(0)
                         for w in np.unique(words)] for u in ev.USERS]).mean(1)
    return centers - centers.mean(0)


def run():
    with np.load(CACHE/'acoustic_features_private.npz') as audio, np.load(SOURCE/'acc_private.npz') as acc:
        idx = audio['indices']
        features, valid = audio['features'].astype(float), audio['valid'].astype(bool)
        users, words = acc['user'][idx], acc['word'][idx]
    result, audits = [], []
    for seed in ev.SEEDS:
        for fold, held in enumerate(FOLDS):
            folder = ev.PRIVATE/f'seed{seed}'
            with np.load(folder/f'targets_fold{fold}_private.npz') as cache:
                assert np.array_equal(cache['indices'], idx)
                training = cache['mask'].astype(bool)
                standardized = (features-cache['mean'])/cache['std']
                assert not np.isin(words[training],held).any()
                _, _, _, _, decomposition = decompose(cache['target'].astype(float),users,words,training)
                audits.append(dict(seed=seed,fold=fold,**decomposition))
            held_mask = valid & np.isin(words,held)
            labels, vocab = users[held_mask], words[held_mask]
            actual = standardized[held_mask]
            assert all(((labels==u)&(vocab==w)).any() for u in ev.USERS for w in held)
            actual_profile = profile(actual,labels,vocab)
            with np.load(folder/f'predictions_fold{fold}_private.npz') as predictions:
                assert np.array_equal(predictions['indices'],idx)
                for arm in ('P3','P4','P5'):
                    pred = predictions[arm][held_mask].astype(float)
                    for label, sl in [('pitch7',slice(7)),('spectrum32',slice(7,None))]:
                        p,y = pred[:,sl],actual[:,sl]
                        x_id,y_id = profile(p,labels,vocab),actual_profile[:,sl]
                        residual_p,residual_y = p.copy(), y.copy()
                        for u in ev.USERS:
                            for w in held:
                                cell = (labels==u)&(vocab==w)
                                residual_p[cell] -= p[cell].mean(0)
                                residual_y[cell] -= y[cell].mean(0)
                        result.append(dict(arm=arm,seed=seed,fold=fold,group=label,
                             mae=float(np.abs(p-y).mean()),
                             r2=float(1-np.square(p-y).sum()/np.square(y-y.mean(0)).sum()),
                             speaker_profile_r=float(np.corrcoef(x_id.ravel(),y_id.ravel())[0,1]),
                             within_cell_residual_r=float(np.corrcoef(residual_p.ravel(),residual_y.ravel())[0,1])))
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/'decomposition_audit_public.json',audits)
    write_json(OUT/'observability_public.json',dict(
        scope='Archived predictors on four held words per training-pool fold. Within-cell residual correlations are within recording, not independent re-recording estimates.',
        rows=result))
    for group in ('pitch7','spectrum32'):
        values=[r for r in result if r['group']==group and r['arm']=='P3']
        print(group,{k:round(float(np.mean([r[k] for r in values])),4)
                     for k in ('r2','speaker_profile_r','within_cell_residual_r')})


if __name__=='__main__':
    run()
