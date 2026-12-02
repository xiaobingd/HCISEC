"""Isolate which training-only acoustic targets lower known-user verification errors."""
import json
import sys
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import evaluate_word_transfer as ev
from context import ROOT, SOURCE, DEV, OPT, FOLDS
from coverage_confirmation import tail_summary
from matched_k12_coverage import make_scorer, write_json
from operating_targets import training_spaces
from statistics import paired
from verify import independent_metrics
sys.path.append(str(ROOT/'experiments/audio_crossfit_acoustic_audit_20261130'))
from segment_stats import acc_segments

FEATURES={'voicing':[0],'period':[1],'shape':list(range(2,18))}
GROUPS={'none':[],**FEATURES,'voicing_period':[0,1],'voicing_shape':[0]+FEATURES['shape'],
        'period_shape':[1]+FEATURES['shape'],'all':list(range(18))}
CONTROLS=('raw','correct','wrong','shift')

def prepare_heads(x,words,users,reg,columns,control,extra,original=False):
    vibration=x[:,:,:147].reshape(len(x),4,3,7,7).mean(-1).reshape(len(x),4,21)
    vibration-=vibration.mean(1,keepdims=True)
    heads=[]
    for fold,held in enumerate(FOLDS):
        tr=np.isin(words,[v for v in OPT if v not in held])
        rem=vibration
        if columns:
            tag='wrong' if control=='wrong' else 'true'
            with np.load(ROOT/f'outputs/vr261119_10x40_raw_acc/segment_correspondence/{tag}_{fold}_private.npz') as m:
                p=((x-m['xmean'])/m['xscale'])@m['coef'][columns].T+m['intercept'][columns]
            p=p-p.mean(1,keepdims=True)
            if control=='shift':p=np.roll(p,2,axis=1)
            model=Ridge(alpha=100,fit_intercept=False).fit(p[tr].reshape(-1,len(columns)),vibration[tr].reshape(-1,21))
            rem=vibration-p@model.coef_.T
        if original:
            pieces=[]
            for j,uid in enumerate(ev.USERS):
                if columns:
                    own=tr&(users==uid)
                    ind=Ridge(alpha=100,fit_intercept=False).fit(p[own].reshape(-1,len(columns)),vibration[own].reshape(-1,21))
                    rem=vibration-p@(.75*model.coef_+.25*ind.coef_).T
                cov=np.einsum('ntd,ntp->ndp',rem,rem).reshape(len(x),-1)/4
                z=ev.unit((cov-cov[tr].mean(0))/cov[tr].std(0).clip(1e-6))
                pieces.append((z,ev.unit(z[reg[j]].mean(0))))
            heads.append(pieces)
            continue
        cov=np.einsum('ntd,ntp->ndp',rem,rem)/4
        tri=np.triu_indices(21)
        v=cov[:,tri[0],tri[1]]
        def normalize(block):
            return ev.unit((block-block[tr].mean(0))/block[tr].std(0).clip(1e-6))
        z=normalize(v)
        if extra:
            z=ev.unit(np.concatenate([z,normalize(x.mean(1))],axis=1))
        train=np.r_[np.flatnonzero(np.isin(words,held)),reg.ravel()]
        assert len(np.unique(train))==len(train) and not tr[train].any()
        models=[]
        for uid in ev.USERS:
            target=users[train]==uid
            svm=SVC(kernel='rbf',gamma=1.,C=2.,class_weight='balanced')
            models.append(svm.fit(z[train],target))
        heads.append((z,models))
    return heads

def experiment(out,private,models,tasks,u,w,roles,provenance,ii,confirmation=False,extra=False,original=False,increment=False):
    output=ROOT/'outputs/vr261202_audio_component_target7'/('increment' if increment else ('personal_cosine' if original else ('with_spectral_mean' if extra else 'covariance')))
    output.mkdir(parents=True,exist_ok=True)
    weight=.2 if original else .35
    write_json(output/'protocol_public.json',dict(groups=GROUPS,seeds=[42,43,44],goal='macro FRR <.07 and macro FAR <=.05, historical check only after dev attribution gate',backend='original target-specific residual cosine' if original else 'per-fold OVR RBF, C=2 gamma=1 balanced; four encoder-held training words plus fixed K12; shared residual coefficients from eight other words',fusion_weight=weight,calibration_impostor_quantile=.9525,with_spectral_mean=extra,selection='select on development among correct subsets with FAR<=5%; prioritize FRR<7%, then lowest FRR then HTER. If none under FAR limit, order by FAR then FRR; compare selected component to wrong-window, time shift, raw, dual at same operating rule before using historical data'))
    with np.load(SOURCE/'acc_private.npz') as d:
        words=d['word'];users=d['user'];x=acc_segments(d,np.arange(len(words)))
    reg=np.array([[i for v in [20,21,22,35] for i in np.flatnonzero((u==uid)&(w==v))[:3]] for uid in ev.USERS])
    bases=[]
    for seed in [42,43,44]:
        spaces=training_spaces(private,'P3',{k:v for k,v in models['P3'].items() if k[1]==seed})
        bases.append(make_scorer(spaces,{f:{} for f in spaces},reg,'dual'))
    devsplits=[(np.flatnonzero(np.isin(w,[k for k in DEV if k!=v])),np.flatnonzero(w==v)) for v in DEV]
    _,_,cal,q=tasks[-1];historical=[(cal,q[~np.isin(w[q],[3,9,35,36])])]
    rows=[];summary={}
    raw_cache={}
    if increment:
        write_json(output/'followup_public.json',dict(selection='locked voicing_period from prior development',change='base + 0.2 times correct residual margin minus raw covariance margin, each scaled to calibration impostor standard deviation; same cut rule',gate='both errors versus dual and matched controls, FAR <=5%'))
    def assess(name,cols,control,splits,stage):
        heads=prepare_heads(x,words,users,ii[reg],cols,control,extra,original) if name!='dual' else []
        for rotation,(cal,q) in enumerate(splits):
            assert not set(w[reg].ravel())&set(w[np.r_[cal,q]]) and not set(w[cal])&set(w[q])
            def aux(idx):
                if original:return ev.margin(np.mean([np.stack([z[ii[idx]]@g for z,g in pieces],1) for pieces in heads],0))
                return ev.margin(np.mean([np.stack([m.decision_function(z[ii[idx]]) for m in svms],1) for z,svms in heads],0))
            ac=aux(cal) if heads else None
            locks=[]
            neg=u[cal,None]!=ev.USERS
            if increment and name=='none':
                raw_cache[stage,rotation,'cal']=ac
            for base in bases:
                c=base(cal);factor=0.
                if heads:
                    factor=c[neg].std()/max(ac[neg].std(),1e-10)
                    if increment:
                        raw=raw_cache[stage,rotation,'cal'];rf=c[neg].std()/max(raw[neg].std(),1e-10)
                        c=c+weight*(factor*ac-rf*raw)
                    else:c=(1-weight)*c+weight*factor*ac
                locks.append((factor,rf if increment and heads else 0.,np.nextafter(np.quantile(c[neg],.9525,method='higher'),np.inf)))
            aq=aux(q) if heads else None
            if increment and name=='none':raw_cache[stage,rotation,'q']=aq
            for seed,base,(factor,rf,cut) in zip([42,43,44],bases,locks):
                s=base(q)
                if heads:
                    if increment:s=s+weight*(factor*aq-rf*raw_cache[stage,rotation,'q'])
                    else:s=(1-weight)*s+weight*factor*aq
                for i,uid in enumerate(ev.USERS):
                    rows.append(dict(arm=name,stage=stage,seed=seed,rotation=rotation,user=int(uid),**independent_metrics(u[q]==uid,s[:,i],cut)))
        return tail_summary([r for r in rows if r['stage']==stage and r['arm']==name])
    group_set={k:GROUPS[k] for k in ['none','voicing_period']} if increment else GROUPS
    for name,cols in [('dual',[])]+list(group_set.items()):
        summary[name]=assess(name,cols,'correct',devsplits,'dev')
    eligible=[n for n in group_set if n!='none' and summary[n]['FAR']<=.05]
    selected=min(eligible,key=lambda n:(summary[n]['FRR'],summary[n]['HTER'])) if eligible else min(list(group_set)[1:],key=lambda n:(summary[n]['FAR'],summary[n]['FRR']))
    for control in ['wrong','shift']:
        summary[control]=assess(control,GROUPS[selected],control,devsplits,'dev')
    candidate=summary[selected]
    passed=candidate['FAR']<=.05 and all(candidate[k]<summary[a][k] for k in ['FRR','HTER'] for a in ['dual','none','wrong','shift'])
    write_json(output/'selection_public.json',dict(dev=summary,selected=selected,eligible=eligible,gate=passed))
    test={}
    if passed:
        for a in ['dual','none',selected,'wrong','shift']:
            test[a]=assess(a,GROUPS.get(a,GROUPS[selected] if a!='dual' else []),a if a in ['wrong','shift'] else 'correct',historical,'historical')
    comparisons=[]
    for stage in (['dev','historical'] if passed else ['dev']):
        rr=[r for r in rows if r['stage']==stage]
        comparisons.extend(dict(stage=stage,**r) for r in paired(rr,'arm',selected,['dual','none','wrong','shift'],['FAR','FRR','EER','HTER']))
    write_json(output/'results_public.json',dict(dev=summary,selected=selected,historical=test,per_user_seed=rows,paired=comparisons))
    print('DONE',selected,passed,[(k,round(v['FAR']*100,2),round(v['FRR']*100,2)) for k,v in summary.items()],test.get(selected),flush=True)
if __name__=='__main__':
    import argparse
    from functools import partial
    p=argparse.ArgumentParser();p.add_argument('--spectral-mean',action='store_true');p.add_argument('--original',action='store_true');p.add_argument('--increment',action='store_true');args=p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(4):ev.run(coverage_confirmation=True,coverage_runner=partial(experiment,extra=args.spectral_mean,original=args.original or args.increment,increment=args.increment))
