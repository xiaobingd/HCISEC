"""Measure cross-word speaker profile correlations on held training-pool words."""
import numpy as np
from acoustic_factor_attribution import OUT, GROUP, NAMES
from context import SOURCE, CACHE, FOLDS
from evaluate_word_transfer import PRIVATE, SEEDS, USERS
from matched_k12_coverage import write_json


def centered_profiles(x,u,w,valid,ids):
    z=np.array([[x[(u==uid)&(w==v)&valid].mean(0) for uid in ids] for v in np.unique(w)])
    z-=z.mean(1,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)


def run():
    ids=USERS[USERS!=5]
    with np.load(SOURCE/'acc_private.npz') as src,np.load(CACHE/'acoustic_features_private.npz') as a:
        idx=a['indices'];users,words=src['user'][idx],src['word'][idx]
        audio=a['features'].astype(float);valid=a['valid'].astype(bool)&np.isfinite(audio).all(1)
    rng=np.random.default_rng(20261203)
    perms=np.array([rng.permutation(len(ids)) for _ in range(19999)])
    output=[]
    for mode in ('real_audio','ACC_predictor','wrong_user_predictor'):
        mats=[[] for _ in NAMES]
        for f,held in enumerate(FOLDS):
            fit=np.isin(words,held)
            original=centered_profiles(audio[fit],users[fit],words[fit],valid[fit],ids)
            for seed in ([42] if mode=='real_audio' else SEEDS):
                if mode=='real_audio':
                    other=original
                else:
                    with np.load(PRIVATE/f'seed{seed}'/f'predictions_fold{f}_private.npz') as pred:
                        assert np.array_equal(idx,pred['indices'])
                        other=centered_profiles(pred['P3' if mode=='ACC_predictor' else 'P4'][fit],users[fit],words[fit],valid[fit],ids)
                for g in range(5):
                    a=original[:,:,GROUP==g];b=other[:,:,GROUP==g]
                    mats[g].append(np.mean([a[i]@b[j].T/a.shape[-1] for i in range(4) for j in range(4) if i!=j],axis=0))
        rows=[]
        for name,mat in zip(NAMES,mats):
            avg=np.mean(mat,axis=0);r=float(np.trace(avg))
            null=avg[np.arange(len(ids))[None,:],perms].sum(1)
            rows.append(dict(group=name,source=mode,mean_crossword_pearson=r,identity_permutation_p=float((1+sum(null>=r-1e-12))/(1+len(null)))))
        monotone=0.
        for rank,row in enumerate(sorted(rows,key=lambda row:row['identity_permutation_p'])):
            monotone=max(monotone,(len(rows)-rank)*row['identity_permutation_p'])
            row['holm_p']=min(1.,monotone)
        output.extend(rows)
    write_json(OUT/'observability_public.json',dict(protocol='For each held word and feature dimension subtract over-speaker mean, L2-normalize across nine targets, average paired identity Pearson across different words, dimensions, folds, seeds. Same global identity permutations for all comparisons. Training-pool diagnostic only.',rows=output))
    print([(r['group'],round(r['mean_crossword_pearson'],3),r['holm_p']) for r in output if r['source']=='ACC_predictor'])


if __name__=='__main__':run()
