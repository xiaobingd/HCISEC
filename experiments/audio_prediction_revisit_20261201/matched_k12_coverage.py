"""Matched-budget single-word authentication under changes to enrollment vocabulary."""
import json

import numpy as np

from context import DEV, OPT, SOURCE, ROOT, base, sha
from evaluate import metrics
from evaluate_word_transfer import ARMS, USERS, cos, margin, unit
from operating_targets import FIELDS, aggregate, threshold, training_spaces, trial_scores
from statistics import paired
from verify import independent_metrics


# Ordering follows the existing vocabulary IDs, fixed independently of measured outcomes.
EN = (3, 9)
ZH = (35, 36)
GALLERIES = {
    'original': (20,21,22,23),
    'english': (20,21,22,EN[0]),
    'chinese': (20,21,22,ZH[0]),
    'both': (20,21,EN[0],ZH[0]),
    'english_alt': (20,21,22,EN[1]),
    'chinese_alt': (20,21,22,ZH[1]),
    'both_alt_en': (20,21,EN[1],ZH[0]),
    'both_alt_zh': (20,21,EN[0],ZH[1]),
    'both_alt_both': (20,21,EN[1],ZH[1]),
}
PRIMARY = ('original','english','chinese','both')
SCORERS = ('single','dual','hard_pair')


def design():
    return dict(
        primary='known all ten users, one raw ACC query, no query or enrollment Audio; FAR <=5%, FRR <10%; user macro',
        models='frozen original three seed42 members; per-fold cross-word whitening and known-user training anchor unchanged',
        fit=OPT, dev=DEV, registration={k:list(v) for k,v in GALLERIES.items()},
        fixed_global_gallery_pool=sorted(set(sum((list(g) for g in GALLERIES.values()),[]))),
        K='first 3 nonoverlap windows by ordinal per each of 4 words; identical K12 for development and historical evaluation',
        development_calibration='rotate one of four DEV words as query and other three as calibration; threshold locked separately in each task',
        formal_calibration=base.CAL, formal_query_words=sorted(set(base.SHORT+base.LONG+base.CHINESE)-set(EN+ZH)),
        selection='first select scorer on original gallery, then gallery among original/english/chinese/both with chosen scorer; only correct-audio P3 development, lower HTER with EER <= reference +0.15pp, prioritize meeting both targets, otherwise require both rates lower; fallback reference',
        scoring='single=previous whiten+anchor; dual=two 2-word enrollment centers (partition maximizing within-group cosine), each matched with same training anchor, max cosine; hard_pair=single plus top-two rerank for training-selected rivals only',
        hard_pair='per fold choose one rival per user by average four leave-one-word-out ordered cross-user cosine similarities; union undirected edges. For a matching top-two pair blend cosine gap 50:50 with enrollment-distance-scaled signed projection on same-word training difference direction, centered at pair training midpoint',
        sensitivity='5 prespecified alternate word galleries only on P3, no re-selection; all conditions have exactly the same 647 queries, historical only; all baseline and chosen-backend primary galleries reported, all 4 training controls on chosen backend',
        threshold='within each task pooled calibration impostor 95% higher quantile then nextafter towards +inf; no query cutoff or word label at inference',
        excluded_as_query_everywhere=list(EN+ZH), previous_query_windows=913, current_query_windows=647,
        statistics='paired ten users; 10000 user bootstrap samples + exact paired sign permutations; multiple galleries and subsets exploratory')


def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8')


def training_pairs(word_means):
    centers = unit(word_means)
    similarity = np.mean([
        cos(centers[:,j],unit(np.delete(word_means,j,axis=1).mean(1)))
        for j in range(centers.shape[1])
    ],axis=0)
    np.fill_diagonal(similarity,-np.inf)
    edges = {tuple(sorted((i,int(j)))) for i,j in enumerate(similarity.argmax(1))}
    return {(i,j):(unit(unit(centers[i]-centers[j]).mean(0)), (centers[i]+centers[j]).mean(0)/2)
            for i,j in sorted(edges)}


def make_scorer(spaces, pairs, reg, method):
    members = []
    for fold,(_,z,_,anchor) in spaces.items():
        gallery = z[reg]
        prototype = unit(unit(gallery.mean(1)) + anchor)
        dual = None
        if method == 'dual':
            means = gallery.reshape(len(USERS),4,3,-1).mean(2)
            dirs = unit(means)
            partitions = np.array([[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]])
            within = np.stack([(dirs[:,a]*dirs[:,b]).sum(-1)+(dirs[:,c]*dirs[:,d]).sum(-1)
                               for (a,b),(c,d) in partitions],axis=1)
            groups = partitions[within.argmax(1)]
            subcenters = means[np.arange(len(USERS))[:,None,None],groups].mean(2)
            dual = unit(unit(subcenters)+anchor[:,None])
        members.append((z,prototype,dual,pairs[fold]))

    def score(index):
        scores=[]
        for z,prototype,dual,edges in members:
            q = z[index]
            if method=='dual':
                s = np.maximum(cos(q,dual[:,0]),cos(q,dual[:,1]))
            else:
                s = cos(q,prototype)
            if method=='hard_pair':
                top = np.sort(np.argsort(-s,axis=1,kind='stable')[:,:2],axis=1)
                for (i,j),(direction,midpoint) in edges.items():
                    hit=(top[:,0]==i)&(top[:,1]==j)
                    if hit.any():
                        distance = np.linalg.norm(prototype[i]-prototype[j])
                        desired = ((q[hit]-midpoint) @ direction)*distance
                        update = .25*(desired - (s[hit,i]-s[hit,j]))
                        s[hit,i] += update
                        s[hit,j] -= update
            scores.append(s)
        return margin(np.mean(scores,axis=0))
    return score


def choose(rows, field, reference, candidates):
    lookup = {r[field]:r for r in rows}
    old = lookup[reference]
    ok = [lookup[v] for v in candidates if lookup[v]['EER']<=old['EER']+.0015]
    target = [r for r in ok if r['FAR']<=.05 and r['FRR']<.10]
    improved = [r for r in ok if r['FRR']<old['FRR'] and r['FAR']<old['FAR']]
    pool = target or improved
    return min(pool,key=lambda r:r['HTER'])[field] if pool else reference


def run_coverage(out,private,models,tasks,users,words,roles,provenance,source_indices,confirmation=False):
    path=SOURCE/'acc_private.npz'
    audit=json.loads((ROOT/'outputs/vr261127_audio_phonetic_cross_content/data_audit_public.json').read_text())
    assert sha(path)==audit['data_sha256'] and audit['unique_source_hashes']==400
    records=json.loads((SOURCE/'windows_private.json').read_text(encoding='utf-8'))
    with np.load(path) as data:
        ordinal=data['ordinal'][source_indices]
        ids=data['sample_id'][source_indices]
        assert len(set(ids))==len(ids) and all(records[k]['sample_id']==sid for k,sid in zip(source_indices,ids))
    record=np.array([records[k]['record_group'] for k in source_indices])
    reg={}
    for gallery_name,ws in GALLERIES.items():
        rows=[]
        for uid in USERS:
            cells=[]
            for word in ws:
                cell=np.flatnonzero((users==uid)&(words==word))
                first=cell[np.argsort(ordinal[cell])[:3]]
                assert np.array_equal(ordinal[first],[0,1,2])
                cells.extend(first)
            rows.append(cells)
        reg[gallery_name]=np.array(rows)
        assert reg[gallery_name].shape==(10,12) and len(np.unique(rows))==120
    _,previous_reg,formal_cal,previous_q=tasks[-1]
    assert np.array_equal(previous_reg,reg['original'])
    q=previous_q[~np.isin(words[previous_q],EN+ZH)]
    dev=np.flatnonzero(np.isin(words,DEV))
    stages_dev=[(f'dev{j}',dev[words[dev]!=word],dev[words[dev]==word]) for j,word in enumerate(DEV)]
    stages_formal=[('historical',formal_cal,q)]
    assert len(q)==647 and len(dev)==197 and len(formal_cal)==233 and len(previous_q)==913
    assert set(words[q])==set(design()['formal_query_words'])
    enroll=np.unique(np.concatenate([r.ravel() for r in reg.values()]))
    for _,cal,query in stages_dev+stages_formal:
        groups=[set(record[idx]) for idx in (enroll,cal,query)]
        assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        assert not set(OPT)&set(words[np.r_[enroll,cal,query]])
    if confirmation:
        from coverage_confirmation import run_confirmation
        run_confirmation(out,private,models,reg,stages_dev,stages_formal,users,provenance)
        return
    spaces,edges={},{}
    for arm,folds in models.items():
        spaces[arm],centers=training_spaces(private,arm,folds,with_word_centers=True)
        edges[arm]={fold:training_pairs(matrix) for fold,matrix in centers.items()}
    all_rows=[]; summaries=[]; locks={}; max_error=0.

    def evaluate(stages, configs, name):
        nonlocal max_error
        planned=[]; thresholds={}
        for arm,gallery,method in configs:
            scorer=make_scorer(spaces[arm],edges[arm],reg[gallery],method)
            for task,cal,query in stages:
                scores=scorer(cal)
                if method=='single':
                    old=trial_scores(spaces[arm],'whiten_anchor',reg[gallery],cal)
                    assert np.allclose(scores,old,rtol=0,atol=1e-12)
                cut=threshold(scores,users[cal],'far5')
                assert (scores[users[cal,None]!=USERS]>=cut).mean()<=.05
                thresholds[f'{task}_{arm}_{gallery}_{method}']=cut
                planned.append((task,arm,gallery,method,scorer,query,cut))
        lock=private/f'coverage_{name}_private.npz'
        np.savez_compressed(lock,**thresholds)
        locks[name]=dict(count=len(thresholds),sha256=sha(lock))
        write_json(out/'locks_public.json',locks)
        rows=[]
        for task,arm,gallery,method,scorer,query,cut in planned:
            s=scorer(query)
            masks={'all':np.ones(len(query),bool)}
            if name=='formal':
                masks.update({k:np.isin(words[query],v) for k,v in roles.items()})
            for section,mask in masks.items():
                for j,uid in enumerate(USERS):
                    y=users[query[mask]]==uid; value=s[mask,j]
                    m=metrics(y,value,cut);check=independent_metrics(y,value,cut)
                    max_error=max(max_error,*(abs(m[k]-check[k]) for k in check))
                    rows.append(dict(stage=name,task=task,arm=arm,gallery=gallery,method=method,
                                     section=section,user=int(uid),**m))
        summary=[]
        for arm,gallery,method in configs:
            for section in sorted({r['section'] for r in rows}):
                group=[r for r in rows if (r['arm'],r['gallery'],r['method'],r['section'])==(arm,gallery,method,section)]
                by_user=[aggregate([r for r in group if r['user']==uid]) for uid in USERS]
                summary.append(dict(stage=name,arm=arm,gallery=gallery,method=method,section=section,
                                    users_below_frr10=sum(r['FRR']<.10 for r in by_user),**aggregate(group)))
        summaries.extend(summary);all_rows.extend(rows)
        return summary

    stage1=evaluate(stages_dev,[('P3','original',m) for m in SCORERS],'dev_scorer')
    method=choose(stage1,'method','single',SCORERS)
    stage2=evaluate(stages_dev,[('P3',g,method) for g in PRIMARY],'dev_gallery')
    gallery=choose(stage2,'gallery','original',PRIMARY)
    selection=dict(method=method,gallery=gallery,development_scorer=stage1,development_gallery=stage2)
    write_json(out/'selection_public.json',selection)
    print('DEVELOPMENT_LOCK',method,gallery,flush=True)
    configs=list(dict.fromkeys([(arm,g,method) for arm in ARMS for g in PRIMARY]
                               +[('P3',g,'single') for g in PRIMARY]+[('P3',g,method) for g in GALLERIES]))
    evaluate(stages_formal,configs,'formal')
    pairs=[]
    for section in ['all','short','long','chinese']:
        primary=[r for r in all_rows if r['stage']=='formal' and r['section']==section and r['arm']=='P3'
                 and r['method']==method and r['gallery'] in PRIMARY]
        # Compare each gallery to original, with Holm across the three contrasts per metric.
        for r in paired(primary,'gallery','original',list(PRIMARY[1:]),FIELDS):
            pairs.append(dict(section=section,**r))
    chosen=[r for r in all_rows if r['stage']=='formal' and r['section']=='all' and r['method']==method and r['gallery']==gallery]
    pairs.extend(dict(section='all',**r) for r in paired(chosen,'arm','P3',['ACC','P4','P5'],FIELDS))
    assert max_error<1e-10
    per_user=[r for r in all_rows if r['stage']=='formal']
    artifact=dict(selection=dict(method=method,gallery=gallery),summary=summaries,formal_per_user=per_user,
                  dev_per_user=[r for r in all_rows if r['stage']!='formal'],paired=pairs,
                  role_counts=dict(training=621,development=len(dev),formal_cal=len(formal_cal),query=len(q),
                                   query_sections={k:int(np.isin(words[q],v).sum()) for k,v in roles.items()}),
                  training_edges={str(fold):[[i+1,j+1] for i,j in e] for fold,e in edges['P3'].items()},
                  record_overlap=0,data_sha256=audit['data_sha256'],provenance=provenance,metric_replay_error=max_error)
    write_json(out/'results_public.json',artifact)
    print('PRIMARY',json.dumps([r for r in summaries if r['stage']=='formal' and r['section']=='all' and r['arm']=='P3'
                                and r['gallery'] in PRIMARY and r['method']==method]),flush=True)
