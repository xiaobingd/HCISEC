"""Separate registration outlier pruning from a smaller-cohort evaluation."""
import json
import numpy as np

from audit_registration_weights import CACHE, FOLDS, OUT, PRIVATE, SEEDS, SOURCE, unit
from audit_enrollment_anchor import sha
from evaluate import metrics
from statistics import paired
from verify import independent_metrics


def margins(query, templates):
    similarity = np.einsum('nd,ud->nu', query, templates, optimize=False)
    rivals = np.stack([np.delete(similarity, i, axis=1).max(1) for i in range(len(templates))], axis=1)
    return similarity - rivals


def run(from_results=False):
    out = OUT / ('difficult_data_posthoc' if from_results else 'difficult_data')
    out.mkdir(parents=True, exist_ok=True)
    fixed_exclusion = None
    ranking = []
    if from_results:
        results = json.loads((OUT/'count_results_public.json').read_text(encoding='utf-8'))
        eligible = [r for r in results['per_user_word_seed'] if r['arm']=='P3' and r['K']==6]
        for user in range(1, 11):
            rows = [r for r in eligible if r['user'] == user]
            ranking.append(dict(user=user, EER=float(np.mean([r['EER'] for r in rows])), FRR=float(np.mean([r['FRR'] for r in rows]))))
        ranking.sort(key=lambda row: (-row['EER'], row['user']))
        fixed_exclusion = ranking[0]['user']
    rule = dict(seed=SEEDS, folds=FOLDS, registration='2 words x first 3 windows, or best 3 of first 4 by mean same-word ACC192 cosine',
                restricted='exclude globally worst original P3 K6 mean query EER, breaking any tie by smaller anonymous ID' if from_results else 'exclude one identity per word rotation by lowest median own ACC margin on calibration, with earlier anon ID breaking ties',
                excluded_user=fixed_exclusion, posthoc_query_selected=from_results,
                restricted_scope='remove identity from roster, calibration and queries. Original training unchanged.',
                threshold='pooled impostor 95th percentile higher and nextafter, separate by roster and method',
                held_words='historical exploratory, no formal 913 queries, no Audio at evaluation')
    (out/'protocol_public.json').write_text(json.dumps(rule, indent=2), encoding='utf-8')
    data = np.load(SOURCE/'acc_private.npz')
    cache = np.load(CACHE/'reference_embeddings_private.npz')
    indices, reference = cache['indices'], cache['embeddings'].astype(float)
    users, words = data['user'][indices], data['word'][indices]
    roster = np.arange(1, 11)
    roles, tasks = [], []
    for fold, held in enumerate(FOLDS):
        acc = reference[fold]
        for rotation in range(4):
            regwords = [held[(rotation+2)%4], held[(rotation+3)%4]]
            reg = np.array([[np.flatnonzero((users==uid)&(words==word))[:4] for word in regwords] for uid in roster])
            cal = np.flatnonzero(words == held[(rotation+1)%4]); query = np.flatnonzero(words == held[rotation]); original = reg[:, :, :3]
            assert reg.shape == (10,2,4) and not np.isin(reg, np.r_[cal,query]).any()
            z = acc[reg]
            consistency = np.sum(z*(z.sum(2, keepdims=True)-z), axis=-1)/3
            positions = np.sort(np.argsort(-consistency, axis=-1, kind='stable')[..., :3], axis=-1)
            selected = np.take_along_axis(reg, positions, axis=-1)
            base_scores = margins(acc[cal], unit(acc[original].mean((1,2))))
            difficulty = [np.median(base_scores[users[cal]==uid, uid-1]) for uid in roster]
            exclude = fixed_exclusion if from_results else int(roster[np.argmin(difficulty)])
            kept = roster[roster!=exclude]; cal9 = cal[users[cal]!=exclude]; query9 = query[users[query]!=exclude]
            roles.append(dict(fold=fold, query_word=int(words[query][0]), calibration_word=int(words[cal][0]),
                              excluded_user=exclude, query_total=len(query), query_retained=len(query9),
                              registration_replacements=int((selected==reg[:,:,-1:]).sum())))
            for seed in SEEDS:
                pred = np.load(PRIVATE/f'seed{seed}'/f'predictions_fold{fold}_private.npz')
                assert np.array_equal(indices, pred['indices'])
                fusion = unit(np.concatenate([acc,.5*unit(pred['P3'])],1))
                for arm, feature in [('ACC',acc),('P3',fusion)]:
                    p = unit(feature[original].mean((1,2)))
                    pruned = unit(feature[selected].mean((1,2)))
                    for name, ids, cc, qq, template in [('full',roster,cal,query,p),('pruned_registration',roster,cal,query,pruned),('restricted_cohort',kept,cal9,query9,p[kept-1])]:
                        s = margins(feature[cc], template)
                        tau = float(np.nextafter(np.quantile(s[users[cc,None]!=ids], .95, method='higher'),np.inf))
                        tasks.append((seed,fold,arm,name,ids,qq,feature,template,tau))
    path=PRIVATE/('difficult_posthoc_thresholds_private.npz' if from_results else 'difficult_data_thresholds_private.npz')
    np.savez_compressed(path,values=np.array([t[-1] for t in tasks]))
    (out/'threshold_lock_public.json').write_text(json.dumps(dict(count=len(tasks),sha256=sha(path),query_scores_before_lock=0)),encoding='utf-8')
    rows=[]; error=0.
    for seed,fold,arm,name,ids,q,z,p,tau in tasks:
        scores=margins(z[q],p)
        for i,uid in enumerate(ids):
            labels=users[q]==uid; actual=metrics(labels,scores[:,i],tau); expected=independent_metrics(labels,scores[:,i],tau)
            error=max(error,*(abs(actual[k]-expected[k]) for k in expected))
            rows.append(dict(seed=seed,fold=fold,word=int(words[q][0]),arm=arm,group=name,user=int(uid),**actual))
    assert error<1e-10
    keys=['EER','HTER','FAR','FRR','AUC']; summary=[]; comparisons=[]
    baseline=json.loads((OUT/'count_results_public.json').read_text(encoding='utf-8'))
    for arm in ['ACC','P3']:
        hold=[r for r in rows if r['arm']==arm]
        for group in ['full','pruned_registration','restricted_cohort']:
            filtered=[r for r in hold if r['group']==group]
            summary.append(dict(arm=arm,group=group,**{k:float(np.mean([r[k] for r in filtered])) for k in keys}))
            if group=='full':
                old=next(r for r in baseline['summary'] if r['arm']==arm and r['K']==6)
                assert all(abs(old[k]-summary[-1][k])<1e-12 for k in keys)
        comparisons.extend(dict(arm=arm,**r) for r in paired([r for r in hold if r['group']!='restricted_cohort'],'group','pruned_registration',['full'],keys))
    result=dict(summary=summary,roles=roles,per_user_word_seed=rows,comparisons=comparisons,independent_metric_max_error=error,posthoc_query_selected=from_results,user_ranking=ranking)
    (out/'results_public.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print(json.dumps(dict(summary=summary,roles=roles,error=error),indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--from-results', action='store_true')
    run(parser.parse_args().from_results)
