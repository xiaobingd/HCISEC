"""Use predicted acoustic tokens to route local identity-token comparisons."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import evaluate_word_transfer as ev
from context import CACHE, SOURCE, DEV, FOLDS, IdentityEncoder
from objective import Predictor
from matched_k12_coverage import make_scorer, write_json
from operating_targets import training_spaces, threshold
from coverage_confirmation import tail_summary
from verify import independent_metrics

def tokens(model,x,mask,acoustic):
    parts=[]
    with torch.inference_mode():
        for start in range(0,len(x),40):
            h=model.backbone(x[start:start+40])
            values=[]
            for idx in torch.tensor_split(torch.arange(h.shape[-1]),4):
                m=mask[start:start+40,idx].float()
                m=m/m.sum(1,keepdim=True).clamp_min(1)
                b=h[:,:,idx];mean=(b*m[:,None]).sum(2)
                std=(((b-mean[:,:,None]).square()*m[:,None]).sum(2)+1e-6).sqrt()
                v=torch.cat([mean,std],1)
                values.append((model.head(v) if acoustic else v).numpy())
            parts.append(np.stack(values,1))
    return ev.unit(np.concatenate(parts).astype(float))

def local(z,router,reg,idx,valid):
    # Balance mass across observable time bins on each side of a trial.
    identity=np.einsum('ntd,ukvd->nuktv',z[idx],z[reg],optimize=True)
    a=valid[idx,None,None,:,None];b=valid[reg][None,:,:,None,:]
    left=a/a.sum(-2,keepdims=True);right=b/b.sum(-1,keepdims=True)
    if router is None:
        plan=left*right
    else:
        sim=np.einsum('ntd,ukvd->nuktv',router[idx],router[reg],optimize=True)
        plan=np.exp((sim-1)/.15)*a*b
        for _ in range(35):
            plan*=left/np.maximum(plan.sum(-1,keepdims=True),1e-20)
            plan*=right/np.maximum(plan.sum(-2,keepdims=True),1e-20)
        assert np.max(abs(plan.sum((-1,-2))-1))<1e-6
    return (plan*identity).sum((-1,-2)).mean(2)

def run(out,private,models,tasks,u,w,roles,provenance,ii,confirmation=False,standardized=False):
    out=out.parent/('local_transport_standardized' if standardized else 'local_acoustic_transport')
    out.mkdir(exist_ok=True)
    protocol=dict(seed=42,folds=3,bins=4,temperature=.15,iterations=35,weight=.2,
        gallery=[20,21,22,35],arms=['dual','uniform','identity','P3','P4','P5'],
        score='same frozen P3 dual score; auxiliary registration-query identity matching weighted by a balanced transport plan based on local predicted acoustic features; all local scores averaged over 12 enrollments and 3 folds before competitor margin',
        gate='P3 must have FAR <=5%, lower FRR and HTER than dual, uniform, identity and both audio mismatch routers on development; only then evaluate historical pool')
    protocol['standardized']=standardized
    protocol['followup']='when standardized, center tokens on training-fold mean and scale by 50% shrunk within-person variance; equalize score scales by calibration impostor standard deviations before fixed 20% mix'
    write_json(out/'protocol_public.json',protocol)
    with np.load(SOURCE/'acc_private.npz') as data:
        allraw=data['acc'];allmask=data['valid'];words=data['word'];users=data['user']
        raw=allraw[ii];mask=torch.tensor(allmask[ii])
    valid=np.stack([a.any(1).numpy() for a in torch.tensor_split(mask,4,dim=1)],1)
    assert valid.any(1).all()
    reg=np.array([[i for word in protocol['gallery'] for i in np.flatnonzero((u==uid)&(w==word))[:3]] for uid in ev.USERS])
    assert reg.shape==(10,12)
    spaces=training_spaces(private,'P3',models['P3'])
    base=make_scorer(spaces,{i:{} for i in spaces},reg,'dual')
    features=[]
    for f in range(3):
        norm=np.load(CACHE/f'normalization_fold{f}_private.npz')
        x=torch.tensor((raw-norm['mean'][None,:,None])/norm['std'][None,:,None])
        enc=IdentityEncoder(8);enc.load_state_dict(torch.load(CACHE/f'reference_fold{f}_private.pt',weights_only=True)['model'])
        z=tokens(enc.eval(),x,mask,False);routers=dict(uniform=None,identity=z)
        for arm in ['P3','P4','P5']:
            net=Predictor(arm);net.load_state_dict(torch.load(private/'seed42'/f'predictor_fold{f}_{arm}_private.pt',weights_only=True)['model'])
            routers[arm]=tokens(net.eval(),x,mask,True)
        if standardized:
            train=np.flatnonzero(np.isin(words,FOLDS[f]))
            assert not np.isin(train,ii).any()
            tx=torch.tensor((allraw[train]-norm['mean'][None,:,None])/norm['std'][None,:,None])
            tm=torch.tensor(allmask[train]);tv=np.stack([v.any(1).numpy() for v in torch.tensor_split(tm,4,dim=1)],1)
            def fit_transform(e,t):
                cells=[t[(users[train]==uid)[:,None]&tv] for uid in ev.USERS]
                center=np.mean([c.mean(0) for c in cells],0)
                var=np.mean([c.var(0) for c in cells],0)
                return ev.unit((e-center)/np.sqrt(.5*var+.5*var.mean()+1e-12))
            z=fit_transform(z,tokens(enc,tx,tm,False));routers['identity']=z
            for arm in ['P3','P4','P5']:
                net=Predictor(arm);net.load_state_dict(torch.load(private/'seed42'/f'predictor_fold{f}_{arm}_private.pt',weights_only=True)['model'])
                routers[arm]=fit_transform(routers[arm],tokens(net.eval(),tx,tm,True))
        features.append((z,routers))
    def score(arm,idx):
        if arm=='dual':return base(idx)
        s=np.mean([local(z,r[arm],reg,idx,valid) for z,r in features],0)
        return ev.margin(s)
    rows=[]
    def assess(arm,stage,idx,rotations):
        local_margin=score(arm,idx);baseline=base(idx)
        for j,(cal,q) in enumerate(rotations):
            assert not set(w[reg].ravel())&set(w[idx]) and not set(w[idx[cal]])&set(w[idx[q]])
            neg=u[idx[cal],None]!=ev.USERS
            factor=baseline[cal][neg].std()/max(local_margin[cal][neg].std(),1e-10) if standardized else 1.
            s=baseline if arm=='dual' else .8*baseline+.2*factor*local_margin
            cut=threshold(s[cal],u[idx[cal]],'far5')
            for i,uid in enumerate(ev.USERS):
                rows.append(dict(arm=arm,stage=stage,rotation=j,user=int(uid),**independent_metrics(u[idx[q]]==uid,s[q,i],cut)))
        return tail_summary([r for r in rows if r['arm']==arm and r['stage']==stage])
    dev=np.flatnonzero(np.isin(w,DEV))
    summary={a:assess(a,'dev',dev,[(w[dev]!=v,w[dev]==v) for v in DEV]) for a in protocol['arms']}
    ref=summary['P3'];passes=ref['FAR']<=.05 and all(ref['FRR']<v['FRR'] and ref['HTER']<v['HTER'] for a,v in summary.items() if a!='P3')
    formal={}
    if passes:
        _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],[3,9,35,36])];idx=np.r_[cal,q]
        for a in protocol['arms']:
            formal[a]=assess(a,'historical',idx,[(np.arange(len(cal)),np.arange(len(cal),len(idx)))])
    write_json(out/'results_public.json',dict(dev=summary,promoted=passes,historical=formal,per_user=rows))
    print('RESULT',json.dumps(summary),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    import argparse
    from functools import partial
    parser=argparse.ArgumentParser()
    parser.add_argument('--standardized',action='store_true')
    with threadpool_limits(limits=4):ev.run(coverage=True,coverage_runner=partial(run,standardized=parser.parse_args().standardized))
