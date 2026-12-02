"""Only enable the learned acoustic correction for claims benefiting on separate words."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from residual_components import GROUPS, acc_segments, prepare_heads
from context import ROOT, SOURCE, DEV
import evaluate_word_transfer as ev
from coverage_confirmation import tail_summary
from matched_k12_coverage import make_scorer, write_json
from operating_targets import training_spaces
from verify import independent_metrics
from operating_targets import threshold

def run(out,private,models,tasks,u,w,roles,provenance,ii,confirmation=False):
    output=ROOT/'outputs/vr261202_audio_component_target7/user_transfer'
    output.mkdir(parents=True,exist_ok=True)
    cols=GROUPS['voicing_period']
    write_json(output/'protocol_public.json',dict(features='voicing + periodicity fixed from prior development',modes=['dual','correct','wrong','shift','raw'],gate_fit='within each identity, require at least one improved word, at least two non-worse words, mean FRR decrease and mean FAR increase <= 0.5pp. Train selection on three DEV words then predict fourth. For historical use all four DEV words. No user removed.',score='old P3 dual, learned residual cosine 20% for enabled claims; common gate shared by all wrong and raw controls',threshold='original production pooled 95% quantile on all 233 separate calibration windows; recalibrate using the actual enabled claims',promotion='nested DEV FAR<=5%, strict FRR and HTER decrease versus dual and matched wrong, shift, raw; historical evaluation only if passed',scope='historical word reuse exploratory; query ACC only; three acoustic base seeds, identical folds'))
    with np.load(SOURCE/'acc_private.npz') as data:
        x=acc_segments(data,np.arange(len(data['word'])));words=data['word'];users=data['user']
    reg=np.array([[k for v in [20,21,22,35] for k in np.flatnonzero((u==uid)&(w==v))[:3]] for uid in ev.USERS]);assert reg.shape==(10,12)
    dev=np.flatnonzero(np.isin(w,DEV))
    _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],[3,9,35,36])]
    assert (len(dev),len(cal),len(q))==(197,233,647)
    assert sum(len(set(words[ii[a]].ravel())) for a in [dev,cal,q,reg])==len(set(words[ii[np.r_[dev,cal,q,reg.ravel()]]]))
    aux={}
    for arm in ['correct','wrong','shift','raw']:
        group=[] if arm=='raw' else cols
        heads=prepare_heads(x,words,users,ii[reg],group,arm,False,True)
        def local(idx,h=heads):
            return ev.margin(np.mean([np.stack([z[ii[idx]]@g for z,g in pieces],1) for pieces in h],0))
        # Keep calibration/development scores only until the gate is locked.
        aux[arm]=(local,local(cal),local(dev))
    plans={};rows=[];mask_counts=[]
    for seed in [42,43,44]:
        sp=training_spaces(private,'P3',{k:v for k,v in models['P3'].items() if k[1]==seed})
        base=make_scorer(sp,{f:{} for f in sp},reg,'dual')
        c,d=base(cal),base(dev);t0=threshold(c,u[cal],'far5');neg=u[cal,None]!=ev.USERS
        scales={a:c[neg].std()/max(v[1][neg].std(),1e-10) for a,v in aux.items()}
        c1=.8*c+.2*scales['correct']*aux['correct'][1];d1=.8*d+.2*scales['correct']*aux['correct'][2]
        t1=threshold(c1,u[cal],'far5')
        changes=[]
        for word in DEV:
            hit=w[dev]==word;y=u[dev[hit],None]==ev.USERS
            accepted=(d1[hit]>=t1).astype(float)-(d[hit]>=t0).astype(float)
            changes.append(np.stack([-(accepted*y).sum(0)/y.sum(0),(accepted*~y).sum(0)/(~y).sum(0)]))
        def gate(ix):
            r=np.array(changes)[ix];g=r[:,0];f=r[:,1]
            return ((g<0).sum(0)>=1)&((g<=0).sum(0)>=2)&(g.mean(0)<0)&(f.mean(0)<=.005)
        for j,word in enumerate(DEV):
            mask=gate([k for k in range(4) if k!=j]);hit=w[dev]==word
            mask_counts.append(dict(seed=seed,held_word=word,enabled=int(mask.sum())))
            for arm in ['dual',*aux]:
                if arm=='dual':scores=d[hit];cut=t0
                else:
                    weight=.2*mask
                    cut=threshold((1-weight)*c+weight*scales[arm]*aux[arm][1],u[cal],'far5')
                    scores=(1-weight)*d[hit]+weight*scales[arm]*aux[arm][2][hit]
                for k,uid in enumerate(ev.USERS):rows.append(dict(stage='dev',arm=arm,seed=seed,word=word,user=int(uid),**independent_metrics(u[dev[hit]]==uid,scores[:,k],cut)))
        plans[seed]=(base,c,scales,gate(list(range(4))))
    def summary(stage):
        return {a:tail_summary([r for r in rows if r['stage']==stage and r['arm']==a]) for a in ['dual',*aux]}
    val=summary('dev');r=val['correct']
    passed=r['FAR']<=.05 and all(r[k]<v[k] for a,v in val.items() if a!='correct' for k in ['FRR','HTER'])
    write_json(output/'selection_public.json',dict(dev=val,passed=passed,gate_counts=mask_counts))
    if passed:
        for seed,(base,c,scales,mask) in plans.items():
            for a in val:
                if a=='dual':cut=threshold(c,u[cal],'far5');s=base(q)
                else:
                    wt=.2*mask;fun,ac,_=aux[a]
                    cut=threshold((1-wt)*c+wt*scales[a]*ac,u[cal],'far5');s=(1-wt)*base(q)+wt*scales[a]*fun(q)
                for k,uid in enumerate(ev.USERS):rows.append(dict(stage='historical',arm=a,seed=seed,user=int(uid),**independent_metrics(u[q]==uid,s[:,k],cut)))
    write_json(output/'results_public.json',dict(dev=val,historical=summary('historical') if passed else {},per_user_seed=rows))
    print('GATE',passed,[(a,round(100*v['FAR'],3),round(100*v['FRR'],3)) for a,v in val.items()],flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):ev.run(coverage_confirmation=True,coverage_runner=run)
