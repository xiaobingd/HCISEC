"""Train registration weights on held-user, held-word cross-word margin utility."""
import json
from itertools import combinations

import numpy as np
from sklearn.linear_model import Ridge

from audit_enrollment_anchor import CACHE, FOLDS, ROOT, SOURCE, base, scores, unit
from evaluate import metrics
from verify import independent_metrics
from statistics import paired

OUT = ROOT / 'outputs/vr261201_audio_prediction_revisit/registration_weights'
PRIVATE = ROOT / 'outputs/vr261119_10x40_raw_acc/prediction_revisit_20261201'
SEEDS = [42, 43, 44]


def read_audio(index):
    unique, inverse = np.unique(index, return_inverse=True)
    path = CACHE / 'acoustic_features_private.npz'
    raw = base.selected_rows(path, 'features', unique)[inverse].reshape((*index.shape, 39))
    valid = base.selected_rows(path, 'valid', unique)[inverse].reshape(index.shape)
    return raw, valid


def agreement(vectors):
    size = vectors.shape[-2]
    return np.sum(vectors * (vectors.sum(-2, keepdims=True) - vectors), axis=-1) / (size - 1)


def features(acc, predicted, raw, valid, mean, std):
    audio = unit(np.where(valid[..., None], (raw - mean) / std, 0.))
    audio_features = [np.where(valid, raw[..., 6], 0.), agreement(audio), valid.astype(float)]
    base_features = [agreement(acc)]
    if predicted is not None:
        base_features.append(agreement(predicted))
    cross = [] if predicted is None else [np.sum(predicted * audio, axis=-1)]
    return np.stack(base_features, -1), np.stack(audio_features, -1), cross


def centered(x):
    return x - x.mean(-2, keepdims=True)


def fit_weight(x, target):
    xc = centered(x).reshape(-1, x.shape[-1]); y = target.ravel()
    std = np.maximum(xc.std(0), 1e-6)
    model = Ridge(alpha=len(y) * 0.1, fit_intercept=False).fit(xc / std, y)
    return model.coef_ / std, max(y.std(), 1e-8)


def weights(x, coefficients, scale):
    pred = centered(x) @ coefficients
    w = 1 + .25 * np.tanh(pred / scale)
    return w / w.sum(-1, keepdims=True), pred


def outcome(z, user, word, pool, owner, regword, available, other, count):
    templates = []
    for anchor_word in other:
        anchor = np.flatnonzero((user == owner) & (word == anchor_word))[:count]
        assert len(anchor) == count
        held = available[~np.isin(word[available], [regword, anchor_word])]
        templates.append(held_utility(z, user, held, pool, anchor, owner))
    result = np.mean(templates, 0)
    return result - result.mean()


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(folds=FOLDS, initialization_seeds=SEEDS, main_K=6, sensitivity_K=4, role_selection='first windows, 2 enrollment words / 1 calibration word / 1 query word', training='eight other words, leave target identity out; within-word centered ridge; alpha=.1 times training rows', utility='move one word template 25% from equal mean toward candidate; equal-word multiword enrollment; genuine mean minus impostor Q95 on other words; within-word centered', weights='1+.25tanh(utility/training utility SD), normalized within word', calibration='pooled impostor calibration Q95 higher order statistic with strict inequality; operating point fixed across users per task and method', wrong_audio='same-word cross-user fixed derangement within each task, shared validity', primary='K6 FRR at target 5% calibration FAR, actual query FAR, EER and HTER; judge Audio against ACC-only weighting and wrong Audio', no_query_audio=True, formal913=False)
    lock = OUT / 'protocol_public.json'; content = json.dumps(protocol, indent=2)
    if lock.exists(): assert lock.read_text(encoding='utf-8') == content
    else: lock.write_text(content, encoding='utf-8')
    data = np.load(SOURCE/'acc_private.npz'); arch = np.load(CACHE/'reference_embeddings_private.npz'); indices = arch['indices']; ref = arch['embeddings'].astype(float); user, word = data['user'][indices], data['word'][indices]
    assert len(indices) == 621 and np.array_equal(np.load(CACHE/'acoustic_features_private.npz')['indices'], indices)
    tasks, roles, skill, utility_tasks = [], [], [], []
    for count in [3, 2]:
        for fold, held in enumerate(FOLDS):
            fit = np.flatnonzero(~np.isin(word, held)); fit_words = sorted(set(word[fit])); raw, valid = read_audio(fit)
            full_raw = np.zeros((len(indices), 39)); full_valid = np.zeros(len(indices), bool); full_raw[fit] = raw; full_valid[fit] = valid
            for seed in SEEDS:
                pre = np.load(PRIVATE/f'seed{seed}'/f'predictions_fold{fold}_private.npz'); assert np.array_equal(indices, pre['indices']); pred = unit(pre['P3']); acc = ref[fold]; fusion = unit(np.concatenate([acc, .5*pred], 1))
                for name, z in [('ACC', acc), ('P3', fusion)]:
                    fits = {}
                    for uid in range(1, 11):
                        available = fit[user[fit] != uid]; mask = full_valid[available]; assert mask.any()
                        a = full_raw[available][mask]; mean = a.mean(0); std = np.maximum(a.std(0), 1e-6)
                        windows, labels = [], []
                        for other in range(1, 11):
                            if other == uid: continue
                            for w in fit_words:
                                ids = np.flatnonzero((user == other) & (word == w))[:count]; assert len(ids) == count
                                windows.append(ids); labels.append(outcome(z, user, word, ids, other, w, available, [v for v in fit_words if v != w], count))
                        ii = np.array(windows); assert np.isin(ii, available).all()
                        extra = pred[ii] if name == 'P3' else None
                        fa, fb, cross = features(acc[ii], extra, full_raw[ii], full_valid[ii], mean, std)
                        variants = {'ACCweight':fa, 'Audio':np.concatenate([fa, fb], -1)}
                        if cross: variants['AudioAgreement'] = np.concatenate([fa, fb, np.stack(cross, -1)], -1)
                        fits[uid] = (mean, std, {label: fit_weight(x, np.array(labels)) for label, x in variants.items()})
                    for rotation in range(4):
                        rw = [held[(rotation+2)%4],held[(rotation+3)%4]]; reg = np.array([[[j for j in np.flatnonzero((user == uid) & (word == w))[:count]] for w in rw] for uid in range(1,11)]); cal = np.flatnonzero(word == held[(rotation+1)%4]); q = np.flatnonzero(word == held[rotation]); assert reg.shape==(10,2,count) and not np.isin(reg,np.r_[cal,q]).any()
                        audio, valid = read_audio(reg); donor = np.roll(np.arange(10), 1+(fold*4+rotation)%9); shared = valid & valid[donor]; assert np.array_equal(word[reg],word[reg[donor]])
                        if seed==42 and name=='ACC': roles.append(dict(K=2*count, fold=fold, query_word=int(word[q][0]), registration_words=rw, registration_audio_rows=int(reg.size), common_valid=int(shared.sum())))
                        models = {'equal': unit(z[reg].mean((1,2)))}
                        for mode in ['ACCweight','Audio','WrongAudio'] + (['AudioAgreement','WrongAgreement'] if name=='P3' else []):
                            templates=[]
                            for i, uid in enumerate(range(1,11)):
                                mean,std,trained=fits[uid]; j=donor[i] if mode.startswith('Wrong') else i
                                fa,fb,cross=features(acc[reg[i]], pred[reg[i]] if name=='P3' else None, audio[j], shared[i],mean,std)
                                key={'WrongAudio':'Audio','WrongAgreement':'AudioAgreement'}.get(mode,mode)
                                x=fa if key=='ACCweight' else np.concatenate([fa,fb]+([np.stack(cross,-1)] if key=='AudioAgreement' else []),-1)
                                wt, estimate=weights(x,*trained[key]); templates.append(unit((z[reg[i]]*wt[...,None]).sum(1).mean(0)))
                                utility_tasks.append((2*count,fold,seed,name+'_'+mode,uid,q,z,reg[i],estimate))
                            models[mode]=np.stack(templates)
                        for mode, template in models.items():
                            s = scores(z[cal], template)['margin']; neg = s[(user[cal,None] != np.arange(1,11))]; threshold = float(np.nextafter(np.quantile(neg,.95,method='higher'),np.inf));tasks.append((2*count,fold,seed,name+'_'+mode,q,z,template,threshold))
            print('FINISHED_FITTING',2*count,fold,flush=True)
    thresholds=PRIVATE/'registration_weights_thresholds_private.npz';np.savez_compressed(thresholds,values=np.array([task[-1] for task in tasks])); (OUT/'threshold_lock_public.json').write_text(json.dumps(dict(threshold_count=len(tasks),sha256=base.sha(thresholds),target_FAR=.05),indent=2),encoding='utf-8')
    for K,fold,seed,name,uid,q,z,reg,estimate in utility_tasks:
        actual = np.stack([held_utility(z, user, q, reg[j], reg[1-j], uid) for j in range(2)])
        pairs = list(combinations(range(K//2), 2))
        diff = np.array([(estimate[:, l]-estimate[:, r])*(actual[:, l]-actual[:, r]) for l,r in pairs])
        skill.append(dict(K=K,fold=fold,word=int(word[q][0]),seed=seed,user=uid,group=name,utility_rank=float(np.mean((diff>1e-12)+.5*(abs(diff)<=1e-12)))))
    rows=[];error=0.
    for K,fold,seed,name,q,z,p,tau in tasks:
        value=scores(z[q],p)['margin']
        for uid in range(1,11):
            y=user[q]==uid; measured=metrics(y,value[:,uid-1],tau);replay=independent_metrics(y,value[:,uid-1],tau);error=max(error,*[abs(measured[k]-replay[k]) for k in replay]);rows.append(dict(K=K,fold=fold,word=int(word[q][0]),seed=seed,group=name,user=uid,**measured))
    assert error<1e-10
    summary=[];comparisons=[]
    for K in [6,4]:
        r=[a for a in rows if a['K']==K]; utilities=[a for a in skill if a['K']==K]
        for name in sorted(set(a['group'] for a in r)):
            s=[a for a in r if a['group']==name]; t=[a['utility_rank'] for a in utilities if a['group']==name];summary.append(dict(K=K,group=name,utility_rank=float(np.mean(t)) if t else None,**{k:float(np.mean([a[k] for a in s])) for k in ['EER','HTER','FAR','FRR','AUC']}))
        comparisons.extend(dict(K=K,**a) for a in paired(r,'group','P3_Audio',['P3_equal','P3_ACCweight','P3_WrongAudio','ACC_Audio'],['EER','HTER','FAR','FRR']))
    (OUT/'results_public.json').write_text(json.dumps(dict(status='PASS',summary=summary,per_user_word_seed=rows,utility_rank_per_user_word_seed=skill,roles=roles,comparisons=comparisons,independent_metric_max_error=error),separators=(',',':')),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


def held_utility(z,user,q,ids,anchor,uid):
    own=z[ids]; bank=unit(.5*(.25*own+.75*own.mean(0)+z[anchor].mean(0)))
    s=z[q]@bank.T
    return s[user[q]==uid].mean(0)-np.quantile(s[user[q]!=uid],.95,axis=0)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2): audit()
