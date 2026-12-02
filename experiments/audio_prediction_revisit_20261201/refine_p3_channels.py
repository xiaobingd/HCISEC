"""Reweight the original acoustic prediction coordinates using cross-word identity repeatability."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import evaluate_word_transfer as ev
from context import ROOT, CACHE, SOURCE, FOLDS, DEV
from matched_k12_coverage import GALLERIES, EN, ZH, make_scorer, write_json
from operating_targets import threshold, aggregate, training_spaces, FIELDS
from verify import independent_metrics


def channel_weight(pred, audio, users, words, valid, wrong):
    # Each of the four words contributes equally. Compare centered identity profiles
    # on different words, so a shared vocabulary mean cannot predict identity.
    def profiles(x):
        a=np.stack([[x[(users==i)&(words==w)&valid].mean(0) for i in ev.USERS] for w in np.unique(words)])
        a-=a.mean(axis=1,keepdims=True)
        return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
    p,t=profiles(pred),profiles(audio)
    if wrong:
        t=np.roll(t,1,axis=1)
    strength=np.mean([(p[i]*t[j]).sum(0) for i in range(4) for j in range(4) if i!=j],axis=0)
    return np.sqrt(.5+np.maximum(strength,0))


def space(train,test,u,w):
    cells=[[train[(u==i)&(w==word)] for word in np.unique(w)] for i in ev.USERS]
    means=np.array([[x.mean(0) for x in row] for row in cells])
    noise=(means-means.mean(1,keepdims=True)).reshape(-1,train.shape[1])
    _,s,axes=np.linalg.svd(noise,full_matrices=False)
    correction=(1/np.sqrt(1+s*s/((s*s).sum()/train.shape[1]))-1)[:,None]*axes
    def transform(x):
        return ev.unit(x+(x@axes.T)@correction)
    anchor=ev.unit(np.array([[transform(x).mean(0) for x in row] for row in cells]).mean(1))
    return test,transform(test),None,anchor


def experiment(out,private,models,tasks,u,w,roles,provenance,ii,confirmation):
    with np.load(SOURCE/'acc_private.npz') as src,np.load(CACHE/'reference_embeddings_private.npz') as ref,np.load(CACHE/'acoustic_features_private.npz') as a:
        idx=ref['indices']
        assert np.array_equal(idx,a['indices']) and not np.isin(idx,ii).any()
        tu,tw=src['user'][idx],src['word'][idx]
        ordinal=src['ordinal'][ii]
        embeddings=ref['embeddings']
        sound,valid=a['features'],a['valid'].astype(bool)
        valid &= np.isfinite(sound).all(1)
    def first(user,word):
        hit=np.flatnonzero((u==user)&(w==word))
        return hit[np.argsort(ordinal[hit])[:3]]
    reg=np.array([[i for v in GALLERIES['both_alt_zh'] for i in first(uid,v)] for uid in ev.USERS])
    assert reg.shape==(10,12) and len(np.unique(reg))==120
    scorers={}
    for seed in ev.SEEDS:
        folds={k:v for k,v in models['P3'].items() if k[1]==seed}
        spaces={'P3':training_spaces(private,'P3',folds),'correct':{},'wrong':{}}
        for f in range(3):
            fit=np.isin(tw,FOLDS[f])
            with np.load(private/f'seed{seed}'/f'predictions_fold{f}_private.npz') as pred:
                assert np.array_equal(idx,pred['indices'])
                p=ev.unit(pred['P3'][fit].astype(float))
            x=folds[f,seed]
            for method in ('correct','wrong'):
                gain=channel_weight(p,sound[fit],tu[fit],tw[fit],valid[fit],method=='wrong')
                assert np.isfinite(gain).all()
                train=ev.unit(np.concatenate([embeddings[f][fit],.5*ev.unit(p*gain)],axis=1))
                test=ev.unit(np.concatenate([ev.unit(x[:,:192]),.5*ev.unit(x[:,192:]*gain)],axis=1))
                spaces[method][f]=space(train,test,tu[fit],tw[fit])
        for method,sp in spaces.items():
            scorers[method,seed]=make_scorer(sp,{f:{} for f in sp},reg,'dual')
    rows=[]
    def evaluate(stage,splits):
        for (method,seed),score in scorers.items():
            for task,c,q in splits:
                assert not set(w[c])&set(w[q]) and not set(w[reg].ravel())&set(w[np.r_[c,q]])
                cut=threshold(score(c),u[c],'far5')
                values=score(q)
                for j,uid in enumerate(ev.USERS):
                    if uid!=5:
                        rows.append(dict(stage=stage,method=method,seed=seed,task=task,user=int(uid),**independent_metrics(u[q]==uid,values[:,j],cut)))
        return {m:aggregate([r for r in rows if r['stage']==stage and r['method']==m]) for m in ('P3','correct','wrong')}
    dev=evaluate('dev',[(str(v),np.flatnonzero(np.isin(w,[k for k in DEV if k!=v])),np.flatnonzero(w==v)) for v in DEV])
    ref=json.loads((ROOT/'outputs/vr261202_registration_jackknife/selection_public.json').read_text())['development']['P3']
    assert max(abs(ref[k]-dev['P3'][k]) for k in FIELDS)<1e-10
    r,b=dev['correct'],dev['P3']
    passes=r['HTER']<min(b['HTER'],dev['wrong']['HTER']) and r['FAR']<=b['FAR'] and r['FRR']<=b['FRR'] and r['EER']<=b['EER']
    target=ROOT/'outputs/vr261202_p3_channel_refinement'
    target.mkdir(exist_ok=True)
    write_json(target/'selection_public.json',dict(development=dev,promoted=passes))
    hist={}
    if passes:
        _,_,cal,q=tasks[-1]
        hist=evaluate('historical',[('all',cal,q[~np.isin(w[q],EN+ZH)])])
    write_json(target/'results_public.json',dict(development=dev,historical=hist,per_user_seed=rows,promoted=passes))
    print(dev,hist,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        ev.run(coverage_confirmation=True,coverage_runner=experiment)
