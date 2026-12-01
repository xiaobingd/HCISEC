"""Select a scoring rule on development words, then score the frozen historical pool."""
import json
from itertools import product

import numpy as np

from evaluate_word_transfer import ARMS, USERS, cos, unit
from context import sha
from evaluate import metrics
from statistics import paired
from verify import independent_metrics

METRICS = ['EER','HTER','FAR','FRR','AUC']
BASELINE = (1,0.)
CANDIDATES = list(product([1,2,3],[0.,.5,1.]))
FUSION_CANDIDATES = [(gamma,0.) for gamma in [.5,.25,.35,.65,.8]]


def rules(fusion=False):
    candidates=FUSION_CANDIDATES if fusion else CANDIDATES
    return dict(candidates=[list(c) for c in candidates], baseline=list(candidates[0]),
                **({'candidate_fields':['fusion_gamma','beta'], 'competitor_count_fixed':1} if fusion else {}),
                score='mean three fold cosine to target minus mean of k strongest other templates',
                calibration='subtract beta times each user impostor Q95 displacement from pooled Q95, then lock pooled Q95 again',
                selection='P3 four development rotations, lowest HTER among methods with EER <= baseline + 0.15 pp and FAR <= max(baseline, 5%); grid order breaks ties',
                selected_rule_shared_with_all_controls=True, formal_labels_never_select_rule=True)


def tail(x):
    return float(np.quantile(x,.95,method='higher'))


def score(similarity,k):
    rivals = np.stack([np.sort(np.delete(similarity,i,axis=1),axis=1)[:,-k:].mean(1) for i in range(10)],axis=1)
    return similarity-rivals


def calibrate(s,users,beta):
    impostor=users[:,None]!=USERS
    pooled=tail(s[impostor]); personal=np.array([tail(s[impostor[:,i],i]) for i in range(10)])
    corrected=s-beta*(personal-pooled)
    tau=float(np.nextafter(tail(corrected[impostor]),np.inf))
    assert (corrected[impostor]>=tau).mean()<=.05
    return beta*(personal-pooled),tau


def summary(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in METRICS}


def evaluate_backend(out,private,models,tasks,users,words,roles,provenance,fusion_only=False):
    candidates=FUSION_CANDIDATES if fusion_only else CANDIDATES
    base_rule=candidates[0]
    parameter='gamma' if fusion_only else 'k'

    def calibration(task, arm, candidate):
        name,reg,cal,q=task
        primary,beta=candidate
        embeddings=[]
        for z in models[arm].values():
            if fusion_only and arm!='ACC' and primary!=.5:
                z=unit(np.concatenate([z[:,:192],z[:,192:]*(primary/.5)],axis=1))
            embeddings.append(z)
        pieces=[(z,unit(z[reg].mean(1))) for z in embeddings]
        assert len(pieces)==3
        k=1 if fusion_only else primary
        offset,tau=calibrate(score(np.mean([cos(z[cal],p) for z,p in pieces],axis=0),k),users[cal],beta)
        return name,arm,primary,beta,q,pieces,offset,tau

    def lock(plans,phase):
        study='fusion' if fusion_only else 'backend'
        path=private/f'three_member_{study}_{phase}_thresholds_private.npz'
        np.savez_compressed(path,**{f'{name}_{arm}_{k}_{beta}':np.r_[offset,tau] for name,arm,k,beta,_,_,offset,tau in plans})
        return dict(sha256=sha(path),rules=len(plans))

    max_error=0.
    def evaluate(plan,formal):
        nonlocal max_error
        name,arm,primary,beta,q,pieces,offset,tau=plan
        k=1 if fusion_only else primary
        s=score(np.mean([cos(z[q],p) for z,p in pieces],axis=0),k)-offset
        masks={'dev':np.ones(len(q),bool)} if not formal else {'formal_all':np.ones(len(q),bool),'formal_english':np.isin(words[q],roles['short']+roles['long']),**{key:np.isin(words[q],value) for key,value in roles.items()}}
        rows=[]
        for section,mask in masks.items():
            for i,uid in enumerate(USERS):
                label=users[q[mask]]==uid; values=s[mask,i]
                actual=metrics(label,values,tau); expected=independent_metrics(label,values,tau)
                max_error=max(max_error,*(abs(actual[key]-expected[key]) for key in expected))
                rows.append(dict(task=name,arm=arm,beta=beta,section=section,user=int(uid),**{parameter:primary},**actual))
        return rows

    dev=[t for t in tasks if t[0].startswith('dev')]; formal=next(t for t in tasks if t[0]=='formal')
    dev_plans=[calibration(t,'P3',candidate) for candidate in candidates for t in dev]
    dev_lock=lock(dev_plans,'dev')
    dev_rows=[row for plan in dev_plans for row in evaluate(plan,False)]
    dev_summary={c:summary([r for r in dev_rows if (r[parameter],r['beta'])==c]) for c in candidates}
    baseline=dev_summary[base_rule]
    allowed=[c for c in candidates if dev_summary[c]['EER']<=baseline['EER']+.0015 and dev_summary[c]['FAR']<=max(.05,baseline['FAR'])]
    selected=min(allowed,key=lambda c:dev_summary[c]['HTER'])
    selection=dict(selected=selected, candidate_parameter=parameter,candidates=[dict(beta=c[1],passes_guardrails=c in allowed,**{parameter:c[0]},**dev_summary[c]) for c in candidates],dev_thresholds=dev_lock)
    (out/'development_selection_public.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    print('DEVELOPMENT_SELECTED',selected,flush=True)

    formal_plans=[calibration(formal,arm,c) for arm in ARMS for c in dict.fromkeys([base_rule,selected])]
    formal_lock=lock(formal_plans,'formal')
    (out/'formal_threshold_lock_public.json').write_text(json.dumps(formal_lock,indent=2),encoding='utf-8')
    formal_rows=[row for plan in formal_plans for row in evaluate(plan,True)]
    existing=json.loads((out.parent/'efficiency_and_roc/results_public.json').read_text(encoding='utf-8'))
    table=[];comparisons=[]
    for section in ['formal_all','formal_english','short','long','chinese']:
        rows=[r for r in formal_rows if r['section']==section]
        for arm in ARMS:
            for c in dict.fromkeys([base_rule,selected]):
                agg=summary([r for r in rows if r['arm']==arm and (r[parameter],r['beta'])==c])
                table.append(dict(section=section,arm=arm,beta=c[1],**{parameter:c[0]},**agg))
                if c==base_rule:
                    old=next(r for r in existing['summary'] if r['mode']=='three_members' and r['arm']==arm and r['section']==section)
                    assert max(abs(old[key]-agg[key]) for key in METRICS)<1e-12
        chosen=[r for r in rows if (r[parameter],r['beta'])==selected]
        comparisons.extend(dict(section=section,contrast='controls',**r) for r in paired(chosen,'arm','P3',['ACC','P4','P5'],METRICS))
        if selected!=base_rule:
            variants=[dict(r, rule='baseline' if (r[parameter],r['beta'])==base_rule else 'selected') for r in rows if r['arm']=='P3']
            comparisons.extend(dict(section=section,contrast='backend',**r) for r in paired(variants,'rule','selected',['baseline'],METRICS))
    assert max_error<1e-10
    result=dict(selection=selection,summary=table,per_user=dev_rows+formal_rows,comparisons=comparisons,independent_metric_error=max_error,baseline_matches_prior_report=True,provenance=provenance)
    (out/'results_public.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print(json.dumps([r for r in table if r['section'] in ['formal_all','formal_english']]),flush=True)
