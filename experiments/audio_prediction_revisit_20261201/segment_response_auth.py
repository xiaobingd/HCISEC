"""Cross-word verification with within-window predicted acoustic/ACC covariation."""
import sys,json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from context import ROOT,SOURCE,OPT,DEV,FOLDS
import evaluate_word_transfer as ev
from matched_k12_coverage import make_scorer,write_json
from operating_targets import threshold,training_spaces
from coverage_confirmation import tail_summary
from verify import independent_metrics
sys.path.append(str(ROOT/'experiments/audio_crossfit_acoustic_audit_20261130'))
from segment_stats import acc_segments

def study(out,private,models,tasks,u,w,roles,provenance,ii,confirmation=False,residual=False,personal=False,conservative=False,seed=42,dev_only=False):
    out=ROOT/'outputs/vr261202_segment_correspondence'
    evidence=json.loads((out/'results_public.json').read_text())
    cols=sum([evidence['groups'][k] for k in evidence['selected']],[])
    if not cols:return
    spec=dict(selected=evidence['selected'],weight=.2,fit='center within each window; cross-covariance of 3 axes x 7 vibration bands with predicted acoustic descriptors; feature normalization fitted on eight training words per fold',controls=['dual','acc_cov','wrong','shift','true'],gate='correct FAR <=5%, strictly lower FRR and HTER than all controls on development')
    prefix='residual' if residual else 'auth'
    if personal:prefix='personal_residual'
    if conservative:prefix+='_guard'
    if dev_only:prefix+=f'_devseed{seed}'
    if residual:
        spec.update(feature='ridge maps centered predicted acoustic states to local centered vibration on eight training words; covariance of remaining vibration',controls=['dual','acc_cov','wrong','shift','true'])
    spec.update(personal_map_weight=.25 if personal else 0,calibration_FAR_target=.0475 if conservative else .05)
    write_json(out/f'{prefix}_protocol_public.json',spec)
    with np.load(SOURCE/'acc_private.npz') as d:
        x=acc_segments(d,np.arange(len(d['user'])));words=d['word'];users=d['user']
    acc=x[:,:,:147].reshape(len(x),4,3,7,7).mean(-1).reshape(len(x),4,21)
    acc-=acc.mean(1,keepdims=True)
    reg=np.array([[k for word in [20,21,22,35] for k in np.flatnonzero((u==uid)&(w==word))[:3]] for uid in ev.USERS])
    assert reg.shape==(10,12)
    sp=training_spaces(private,'P3',{k:v for k,v in models['P3'].items() if k[1]==seed})
    base=make_scorer(sp,{f:{} for f in sp},reg,'dual')
    sets={a:[] for a in spec['controls'][1:]}
    for f,held in enumerate(FOLDS):
        tr=np.isin(words,[a for a in OPT if a not in held])
        for arm in sets:
            if arm=='acc_cov':p=acc
            else:
                tag='wrong' if arm=='wrong' else 'true'
                with np.load(ROOT/f'outputs/vr261119_10x40_raw_acc/segment_correspondence/{tag}_{f}_private.npz') as m:
                    p=((x-m['xmean'])/m['xscale'])@m['coef'][cols].T+m['intercept'][cols]
                if arm=='shift':p=np.roll(p,2,axis=1)
            centered=p-p.mean(1,keepdims=True)
            if residual and arm!='acc_cov':
                from sklearn.linear_model import Ridge
                fit=Ridge(alpha=100,fit_intercept=False).fit(centered[tr].reshape(-1,len(cols)),acc[tr].reshape(-1,21))
                if personal:
                    pieces=[]
                    for j,uid in enumerate(ev.USERS):
                        own=tr&(users==uid)
                        individual=Ridge(alpha=100,fit_intercept=False).fit(centered[own].reshape(-1,len(cols)),acc[own].reshape(-1,21))
                        rem=acc-centered@(.75*fit.coef_+.25*individual.coef_).T
                        cov=np.einsum('ntd,ntp->ndp',rem,rem).reshape(len(x),-1)/4
                        z=ev.unit((cov[ii]-cov[tr].mean(0))/cov[tr].std(0).clip(1e-6))
                        pieces.append((z,ev.unit(z[reg[j]].mean(0))))
                    sets[arm].append(pieces)
                    continue
                remainder=acc-fit.predict(centered.reshape(-1,len(cols))).reshape(acc.shape)
                v=np.einsum('ntd,ntp->ndp',remainder,remainder).reshape(len(x),-1)/4
            else:
                v=np.einsum('ntd,ntp->ndp',acc,centered).reshape(len(x),-1)/4
            z=ev.unit((v[ii]-v[tr].mean(0))/v[tr].std(0).clip(1e-6))
            sets[arm].append((z,ev.unit(z[reg].mean(1))))
    rows=[]
    def score(arm,idx):
        if personal and arm!='acc_cov':
            return ev.margin(np.mean([np.stack([z[idx]@g for z,g in pieces],1) for pieces in sets[arm]],0))
        return ev.margin(np.mean([ev.cos(z[idx],g) for z,g in sets[arm]],0))
    def assess(arm,stage,splits):
        for j,(cal,q) in enumerate(splits):
            assert not set(w[reg].ravel())&set(w[np.r_[cal,q]]) and not set(w[cal])&set(w[q])
            c=base(cal)
            if arm!='dual':
                cs=score(arm,cal);neg=u[cal,None]!=ev.USERS;factor=c[neg].std()/max(cs[neg].std(),1e-10);c=.8*c+.2*factor*cs
            cut=(np.nextafter(np.quantile(c[u[cal,None]!=ev.USERS],.9525,method='higher'),np.inf)
                 if conservative else threshold(c,u[cal],'far5'))
            s=base(q)
            if arm!='dual':s=.8*s+.2*factor*score(arm,q)
            for i,uid in enumerate(ev.USERS):rows.append(dict(stage=stage,arm=arm,rotation=j,user=int(uid),**independent_metrics(u[q]==uid,s[:,i],cut)))
        return tail_summary([r for r in rows if r['stage']==stage and r['arm']==arm])
    splits=[(np.flatnonzero(np.isin(w,[a for a in DEV if a!=v])),np.flatnonzero(w==v)) for v in DEV]
    dev={a:assess(a,'development',splits) for a in spec['controls']}
    ok=dev['true']['FAR']<=.05 and all(dev['true'][k]<dev[a][k] for k in ['FRR','HTER'] for a in spec['controls'] if a!='true')
    historical={}
    if ok and not dev_only:
        _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],[3,9,35,36])]
        historical={a:assess(a,'historical',[(cal,q)]) for a in spec['controls']}
    write_json(out/f'{prefix}_results_public.json',dict(dev=dev,promoted=ok and not dev_only,gate_met=ok,historical=historical,per_user=rows))
    print('AUTH',json.dumps(dev),flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    import argparse
    from functools import partial
    parser=argparse.ArgumentParser()
    for name in ['residual','personal','conservative','replicate']:parser.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    def run_studies(*values):
        for seed in ([42,43,44] if args.replicate else [42]):
            study(*values,residual=args.residual or args.personal,personal=args.personal,conservative=args.conservative,seed=seed,dev_only=args.replicate)
    with threadpool_limits(4):ev.run(coverage=not args.replicate,coverage_confirmation=args.replicate,coverage_runner=run_studies)
