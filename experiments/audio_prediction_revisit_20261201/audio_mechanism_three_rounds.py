"""Three fixed, historical mechanism audits. No model/threshold selected by query labels."""
import itertools
import json
import numpy as np
import torch
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits

import evaluate_word_transfer as ev
from context import ROOT,CACHE,SOURCE,FOLDS,DEV
from matched_k12_coverage import GALLERIES,EN,ZH,make_scorer,write_json
from operating_targets import aggregate,threshold,training_spaces,FIELDS
from refine_p3_channels import space
from verify import independent_metrics

OUT=ROOT/'outputs/vr261203_audio_mechanism_audit'
METRICS=(*FIELDS,'TAR_at5')


def averages(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in METRICS}


def paired(rows,a,b):
    subjects=[uid for uid in ev.USERS if uid!=5]
    rng=np.random.default_rng(42)
    draws=rng.integers(0,len(subjects),(10000,len(subjects)))
    signs=np.array(list(itertools.product([-1,1],repeat=len(subjects))))
    deltas=[]
    for uid in subjects:
        user=[r for r in rows if r['user']==uid]
        ma,mb=[averages([r for r in user if r['arm']==arm]) for arm in (a,b)]
        deltas.append([ma[k]-mb[k] for k in METRICS])
    result={}
    for j,k in enumerate(METRICS):
        d=np.array(deltas)[:,j]
        result[k]=dict(delta=float(d.mean()),user95=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                       signflip_p=float(np.mean(np.abs((d*signs).mean(1))>=abs(d.mean())-1e-12)))
    return result


def auxiliary_targets(z,y,u,w):
    # User and word means use equal mass per user-word cell.
    people,words=np.unique(u),np.unique(w)
    cells=np.array([[y[(u==uid)&(w==v)].mean(0) for v in words] for uid in people])
    mu=cells.mean((0,1))
    persons=cells.mean(1)[np.searchsorted(people,u)]
    vocab=cells.mean(0)[np.searchsorted(words,w)]
    _,_,axes=np.linalg.svd(z-z.mean(0),full_matrices=False)
    permuted=np.roll(cells.mean(1),1,axis=0)[np.searchsorted(people,u)]
    return dict(real=y,remove_person=y-persons+mu,remove_word=y-vocab+mu,person_mean=persons,
                permuted_person_mean=permuted,word_mean=vocab,acc_pca=(z-z.mean(0))@axes[:39].T)


def experiment(out,private,models,tasks,u,w,roles,provenance,ii,confirmation):
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'protocol_public.json',dict(primary='AUC differences across both word pools; secondary pooled operating errors and query ROC TAR at <=5% FAR. No hyperparameter selection.',round1='P3 vs ACC/P4/P5; seed, user and within-word consistency',round2='matched ridge probes on pure ACC, train-fold only; real, remove/add person, remove/add word, permute person means, ACC PCA targets; ridge=1, 39 outputs',round3='original frozen CNN readout ablations: pitch7 and low-frequency32; fixed branch energy and original-energy sensitivity; eight size-matched random sets per size, fixed before queries',scope='known ten identities; every subject competes, exclude only target U05 from reporting. Same gallery, calibration FPR Q95 and historical query set; identity reference fixed across seeds.'))
    with np.load(SOURCE/'acc_private.npz') as src,np.load(CACHE/'reference_embeddings_private.npz') as ref:
        idx=ref['indices']; assert not np.isin(idx,ii).any()
        tu,tw=src['user'][idx],src['word'][idx];rv=ref['embeddings']
        ordinal=src['ordinal'][ii]
    def first(uid,v):
        hit=np.flatnonzero((u==uid)&(w==v))
        return hit[np.argsort(ordinal[hit])[:3]]
    reg=np.array([[i for v in GALLERIES['both_alt_zh'] for i in first(uid,v)] for uid in ev.USERS])
    assert reg.shape==(10,12) and np.unique(reg).size==120
    _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],EN+ZH)]
    assert len(q)==647 and len(cal)==233
    stages=[('dev',str(v),np.flatnonzero(np.isin(w,[k for k in DEV if k!=v])),np.flatnonzero(w==v)) for v in DEV]+[('history','all',cal,q)]
    def measure(scorers):
        rows=[];wordrows=[]
        for (arm,seed),score in scorers.items():
            for stage,task,c,query in stages:
                assert not set(w[reg].ravel())&set(w[np.r_[c,query]]) and not set(w[c])&set(w[query])
                cut=threshold(score(c),u[c],'far5'); values=score(query)
                for part in (['all'] if stage=='dev' else ['all',*np.unique(w[query])]):
                    keep=np.ones(len(query),bool) if part=='all' else w[query]==part
                    for j,uid in enumerate(ev.USERS):
                        if uid==5:continue
                        truth=u[query[keep]]==uid;s=values[keep,j]
                        m=independent_metrics(truth,s,cut)
                        fp,tp,_=roc_curve(truth,s,drop_intermediate=False)
                        row=dict(stage=stage,task=task if part=='all' else str(part),arm=arm,seed=seed,user=int(uid),**m,TAR_at5=float(tp[fp<=.05].max()))
                        (rows if part=='all' else wordrows).append(row)
        return rows,wordrows
    def scorer(sp):
        return make_scorer(sp,{f:{} for f in sp},reg,'dual')
    def save(name,scorers,contrasts):
        rows,words=measure(scorers)
        arms=sorted({r['arm'] for r in rows})
        summary={};stats={};word_summary=[]
        for stage in ('dev','history'):
            sel=[r for r in rows if r['stage']==stage]
            summary[stage]={arm:averages([r for r in sel if r['arm']==arm]) for arm in arms}
            stats[stage]={a+'-'+b:paired(sel,a,b) for a,b in contrasts}
            within=sel if stage=='dev' else words
            for word in sorted({r['task'] for r in within}):
                for arm in arms:
                    group=[r for r in within if r['task']==word and r['arm']==arm]
                    word_summary.append(dict(stage=stage,word=word,arm=arm,**averages(group)))
        write_json(OUT/(name+'.json'),dict(summary=summary,paired=stats,per_user_seed=rows,word_summary=word_summary))
        print(name,'complete',flush=True)
        return summary
    full={}
    for seed in ev.SEEDS:
        for arm in ev.ARMS:
            if arm=='ACC' and seed!=42:continue
            folds={k:v for k,v in models[arm].items() if k[1]==seed}
            full[arm,seed]=scorer(training_spaces(private,arm,folds))
    result=save('round1',full,[('P3',v) for v in ('ACC','P4','P5')])
    # Historical nine-target replay, in order FAR, FRR, EER, HTER, AUC.
    prior={'ACC':(.05010796,.03521362,.04070327,.04266079,.99080923),
           'P3':(.04501344,.03659080,.03915744,.04080212,.99191715)}
    for arm,expected in prior.items():
        assert np.allclose([result['history'][arm][k] for k in ('FAR','FRR','EER','HTER','AUC')],expected,rtol=0,atol=1e-8)
    probes={}
    for f,held in enumerate(FOLDS):
        keep=np.isin(tw,held);ref=rv[f].astype(float)
        with np.load(private/'seed42'/f'targets_fold{f}_private.npz') as meta:
            assert np.array_equal(idx,meta['indices'])
            mask=meta['mask'].astype(bool);assert not np.any(mask&keep)
            y=meta['target'][mask].astype(float)
        z=ref[mask];usr=tu[mask];word=tw[mask]
        mass=np.array([1/np.sum((usr==i)&(word==v)) for i,v in zip(usr,word)])
        mass/=mass.mean()
        mean=np.average(z,axis=0,weights=mass);x=z-mean
        solver=np.linalg.solve(x.T@(mass[:,None]*x)+np.eye(x.shape[1]),x.T*mass)
        for arm,target in auxiliary_targets(z,y,usr,word).items():
            center=np.average(target,axis=0,weights=mass)
            coef=solver@(target-center)
            def fuse(a):
                return ev.unit(np.concatenate([a,.5*ev.unit((a-mean)@coef+center)],axis=1))
            probes.setdefault(arm,{})[f]=space(fuse(ref[keep]),fuse(models['ACC'][f,42]),tu[keep],tw[keep])
    round2={(a,42):scorer(sp) for a,sp in probes.items()}
    round2['ACC',42]=full['ACC',42]
    save('round2',round2,[('real',b) for b in ('ACC','acc_pca','word_mean','person_mean','remove_person','remove_word','permuted_person_mean')])
    rng=np.random.default_rng(20261203)
    groups={'pitch7':np.arange(7),'low32':np.arange(7,39)}
    for i in range(8):
        perm=rng.permutation(39)
        groups[f'random7_{i}']=perm[:7];groups[f'random32_{i}']=perm[7:]
    ablations={}
    for seed in ev.SEEDS:
        maps={}
        for f,held in enumerate(FOLDS):
            fit=np.isin(tw,held)
            with np.load(private/f'seed{seed}'/f'predictions_fold{f}_private.npz') as pred:
                assert np.array_equal(idx,pred['indices'])
                for arm in ('P3','P4','P5'):
                    p=ev.unit(pred[arm][fit].astype(float))
                    xp=ev.unit(models[arm][f,seed][:,192:])
                    for g,channels in groups.items():
                        if g.startswith('random') and arm!='P3':continue
                        for mode in (['equal','native'] if not g.startswith('random') else ['equal']):
                            def fuse(a,b):
                                block=b[:,channels]
                                if mode=='equal':block=ev.unit(block)
                                return ev.unit(np.concatenate([a,.5*block],axis=1))
                            key=f'{arm}_{g}_{mode}'
                            maps.setdefault(key,{})[f]=space(fuse(rv[f][fit],p),fuse(models['ACC'][f,seed],xp),tu[fit],tw[fit])
        ablations.update({(k,seed):scorer(sp) for k,sp in maps.items()})
    ablations.update(full)
    contrasts=[(f'P3_{g}_equal',other) for g in ('pitch7','low32') for other in ('ACC','P3',f'P4_{g}_equal',f'P5_{g}_equal')]
    save('round3',ablations,contrasts)


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        ev.run(coverage_confirmation=True,coverage_runner=experiment)
