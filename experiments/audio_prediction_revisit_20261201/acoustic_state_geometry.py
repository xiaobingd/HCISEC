"""Training-only acoustic state variation for closed-cohort vibration verification."""
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
import torch
from threadpoolctl import threadpool_limits

import evaluate_word_transfer as ev
from context import ROOT, SOURCE, CACHE, DEV, OPT, FOLDS
from matched_k12_coverage import write_json
from operating_targets import training_spaces, threshold, FIELDS, aggregate
from coverage_confirmation import tail_summary
from statistics import paired
from verify import independent_metrics

OUTPUT = ROOT/'outputs/vr261202_acoustic_state_geometry'
SOURCES = ('acc','audio','repeat','other')
DESIGNS = ('ellipsoid','mixture')

def mean_by_word(x, word):
    return np.stack([x[word==v].mean(0) for v in np.unique(word)])

def center_cells(x, users, words):
    residual=x.copy()
    for uid in ev.USERS:
        for w in np.unique(words):
            hit=(users==uid)&(words==w)
            residual[hit]-=x[hit].mean(0)
    return residual

def state_maps(z,a,u,w,source):
    residual=center_cells(z,u,w)
    if source=='acc':
        _,_,basis=np.linalg.svd(residual,full_matrices=False)
        a=residual@basis[:a.shape[1]].T
    else:
        source_audio=a; a=a.copy()
        rng=np.random.default_rng(20261202)
        if source=='repeat':
            for uid in ev.USERS:
                for word in np.unique(w):
                    ids=rng.permutation(np.flatnonzero((u==uid)&(w==word)))
                    a[ids]=a[np.roll(ids,1)]
        if source=='other':
            for word in np.unique(w):
                donors=np.roll(rng.permutation(ev.USERS),1)
                order=np.roll(donors,-1)
                for uid,donor in zip(order,donors):
                    own=np.flatnonzero((u==uid)&(w==word))
                    pool=np.flatnonzero((u==donor)&(w==word))
                    # donor values always read from the original immutable array below
                    a[own]=source_audio[np.resize(rng.permutation(pool),len(own))]
    a=center_cells(a,u,w)
    a/=np.maximum(a.std(0),1e-6)
    states=[]
    for uid in ev.USERS:
        hit=u==uid
        y=residual[hit];x=a[hit]
        # Ridge conditional means, fitted using equally weighted word cells.
        mass=np.array([1/(len(np.unique(w))*np.sum(w[hit]==v)) for v in w[hit]])
        xx=x*np.sqrt(mass[:,None]);yy=y*np.sqrt(mass[:,None])
        coef=np.linalg.solve(xx.T@xx+np.eye(x.shape[1]),xx.T@yy)
        _,sing,directions=np.linalg.svd(xx@coef,full_matrices=False)
        variance=np.sum(yy*yy)/y.shape[1]
        states.append((directions[:2],sing[:2]**2,max(variance,1e-8)))
    return states

def prototypes(z,anchor,reg):
    bary=z[reg].reshape(10,4,3,-1).mean(2)
    dirs=ev.unit(bary)
    partitions=np.array([[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]])
    within=np.stack([(dirs[:,a]*dirs[:,b]).sum(1)+(dirs[:,c]*dirs[:,d]).sum(1)
                     for (a,b),(c,d) in partitions],1)
    parts=partitions[within.argmax(1)]
    local=bary[np.arange(10)[:,None,None],parts].mean(2)
    return ev.unit(ev.unit(local)+anchor[:,None])

def score(members,query,method,source):
    components=[]
    for z,p,maps in members:
        q=z[query]
        local=np.einsum('nd,ukd->nuk',q,p)
        if method!='dual':
            for j,(directions,eigen,noise) in enumerate(maps[source]):
                if method=='ellipsoid':
                    gap=(q@directions.T)[:,None,:]-(p[j]@directions.T)[None,:,:]
                    ratio=eigen/(noise+eigen)
                    local[:,j]+=.5*((gap**2)@ratio-noise*np.log1p(eigen/noise).sum())
                else:
                    delta=directions[0]*np.sqrt(eigen[0])
                    centers=ev.unit(p[j,:,None,:]+np.array([-delta,delta])[None,:,:])
                    similarity=np.einsum('nd,kad->nka',q,centers)
                    local[:,j]=.08*(logsumexp(similarity/.08,axis=-1)-np.log(2.))
        components.append(local.max(2))
    return ev.margin(np.mean(components,axis=0))

def experiment(out,private,models,tasks,u,w,roles,provenance,ii,confirmation=False):
    OUTPUT.mkdir(exist_ok=True)
    protocol=dict(arms=['ACC','P3'],sources=SOURCES,designs=DESIGNS,seeds=[42,43,44],
        registration_words=[20,21,22,35],K=12,threshold='independent calibration pooled impostor Q95, original production rule',
        training='each fold uses only four backbone-held words in original 12-word pool; center both modalities within user x word. 36-dimensional auxiliary features, ridge 1.0 and equal word mass; identical local maps and two eigenvectors budget for all sources',
        audio='four training-only measured Audio segments, mean and std of 18 local descriptors. Registration/query ACC only',
        geometry='two-component low-rank Gaussian covariance correction including determinant penalty, or symmetric latent acoustic state templates, temperature .08; frozen base dual templates',
        promotion='compare seed-averaged development EER, FAR, FRR, HTER strictly lower and AUC higher than original pure ACC; HTER additionally lower than same backbone matched ACC-side and shuffled state controls. Prefer smallest HTER, then EER. Promote at most one configuration, evaluate all matched controls; historical targets FAR <=5%, FRR <7%',
        scope='all ten known identities; same historical recordings; three seeds share frozen identity reference')
    write_json(OUTPUT/'protocol_public.json',protocol)
    reg=np.array([[k for word in protocol['registration_words'] for k in np.flatnonzero((u==uid)&(w==word))[:3]] for uid in ev.USERS])
    assert reg.shape==(10,12) and len(np.unique(reg))==120
    with np.load(SOURCE/'acc_private.npz') as d, np.load(CACHE/'reference_embeddings_private.npz') as ref, np.load(ROOT/'outputs/vr261119_10x40_raw_acc/segment_correspondence/segments_private.npz') as seg:
        ids=ref['indices']; assert np.array_equal(ids,seg['indices']) and np.array_equal(ids,np.flatnonzero(np.isin(d['word'],OPT)))
        assert not np.isin(ids,ii).any()
        tu,tw=d['user'][ids],d['word'][ids];rv=ref['embeddings'];y=seg['targets']
    acoustic=np.concatenate([y.mean(1),y.std(1)],1)
    assert np.isfinite(acoustic).all()
    members={}
    for seed in [42,43,44]:
        for arm in ('ACC','P3'):
            if arm=='ACC' and seed!=42:
                members[arm,seed]=members[arm,42];continue
            inputs={}
            for f in range(3):
                z=rv[f].astype(float)
                if arm=='P3':
                    with np.load(private/f'seed{seed}'/f'predictions_fold{f}_private.npz') as pred:
                        assert np.array_equal(ids,pred['indices'])
                        z=ev.unit(np.concatenate([z,.5*ev.unit(pred[arm])],1))
                inputs[f,seed]=np.vstack([models[arm][f,seed],z])
            spaces=training_spaces(private,arm,inputs)
            group=[]
            for f,(_,white,_,anchor) in spaces.items():
                z=white[:len(u)];fit=np.isin(tw,FOLDS[f])
                y=acoustic[fit]
                maps={s:state_maps(white[len(u):][fit],y,tu[fit],tw[fit],s) for s in SOURCES}
                group.append((z,prototypes(z,anchor,reg),maps))
            members[arm,seed]=group
    dev=[(str(word),np.flatnonzero(np.isin(w,[v for v in DEV if v!=word])),np.flatnonzero(w==word)) for word in DEV]
    _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],[3,9,35,36])]
    assert len(cal)==233 and len(q)==647 and sum(len(row[2]) for row in dev)==197
    rows=[];summary={}
    def evaluate(arm,method,source,splits,stage):
        label='/'.join((arm,method,source))
        group=[]
        for seed in [42,43,44]:
            for task,c,q in splits:
                assert not set(w[c])&set(w[q]) and not set(w[reg].ravel())&set(w[np.r_[c,q]])
                m=members[arm,seed]
                cut=threshold(score(m,c,method,source),u[c],'far5')
                s=score(m,q,method,source)
                for j,uid in enumerate(ev.USERS):
                    group.append(dict(stage=stage,rule=label,seed=seed,task=task,user=int(uid),**independent_metrics(u[q]==uid,s[:,j],cut)))
        rows.extend(group);return tail_summary(group)
    for arm in ('ACC','P3'):
        for method,source in [('dual','none')]+[(m,s) for m in DESIGNS for s in SOURCES]:
            label='/'.join((arm,method,source))
            summary[label]=evaluate(arm,method,source,dev,'dev')
    pure=summary['ACC/dual/none']
    eligible=[]
    for arm in ('ACC','P3'):
        for method in DESIGNS:
            key=f'{arm}/{method}/audio';r=summary[key]
            if all(r[m]<pure[m] for m in ('EER','FAR','FRR','HTER')) and r['AUC']>pure['AUC'] and all(r['HTER']<summary[f'{arm}/{method}/{s}']['HTER'] for s in ('acc','repeat','other')):
                eligible.append(key)
    winner=min(eligible,key=lambda k:(summary[k]['HTER'],summary[k]['EER'])) if eligible else None
    write_json(OUTPUT/'dev_selection_public.json',dict(summary=summary,eligible=eligible,winner=winner))
    historical={}
    if winner:
        arm,method,_=winner.split('/')
        for key in dict.fromkeys(['ACC/dual/none','P3/dual/none',*[f'{arm}/{method}/{s}' for s in SOURCES],f'ACC/{method}/acc']):
            historical[key]=evaluate(*key.split('/'),[('historical',cal,q)],'historical')
    previous=json.loads((out.parent/'matched_k12_confirmation/results_public.json').read_text())
    if historical:
        for label,arm in [('ACC/dual/none','ACC'),('P3/dual/none','P3')]:
            ref=next(v for v in previous['summary'] if (v['arm'],v['variant'],v['policy'])==(arm,'chosen','global'))
            assert max(abs(ref[k]-historical[label][k]) for k in FIELDS)<1e-10
    stats=[]
    for stage,table in [('dev',summary),('historical',historical)]:
        if not table:continue
        for key in table:
            if not key.endswith('/audio'):continue
            arm,method,_=key.split('/')
            controls=list(dict.fromkeys(['ACC/dual/none',f'{arm}/{method}/acc',f'{arm}/{method}/repeat',f'{arm}/{method}/other']))
            stats.extend(dict(stage=stage,**r) for r in paired([r for r in rows if r['stage']==stage],'rule',key,controls,FIELDS))
    write_json(OUTPUT/'results_public.json',dict(development=summary,historical=historical,winner=winner,per_user_seed=rows,paired=stats))
    print('WINNER',winner,flush=True)
    for name,r in summary.items():print(name,*[round(r[k]*100,3) for k in ('FAR','FRR','EER','HTER')])
    print('HISTORICAL',historical.get(winner),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):ev.run(coverage_confirmation=True,coverage_runner=experiment)

