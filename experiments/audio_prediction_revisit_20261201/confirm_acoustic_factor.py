"""End-to-end follow-up on one group chosen from development-only readout attribution."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import evaluate_word_transfer as ev
from acoustic_factor_attribution import NAMES,GROUP,OUT
from context import CACHE, SOURCE, ROOT,FOLDS,DEV,tensor_hash
from objective import Predictor,grouped_huber
from matched_k12_coverage import GALLERIES,EN,ZH,write_json,make_scorer
from operating_targets import aggregate,training_spaces,threshold
from refine_p3_channels import space
from verify import independent_metrics


def candidate():
    data=json.loads((OUT/'results_public.json').read_text())
    rows=data['shapley']
    values={g:min(float(np.mean([r['HTER'] for r in rows if r['group']==g and r['stage']=='dev' and r['encoder']==enc])) for enc in ('P3','P4')) for g in NAMES}
    best=max(values,key=values.get)
    write_json(OUT/'confirmation_selection.json',dict(values=values,chosen=best,rule='largest worst-backbone development HTER Shapley contribution. Retrain on original 500-step recipe with only the chosen target group permuted. Keep all nine folds/seeds regardless of outcomes. Same dev and historical recordings as prior exploration.'))
    return NAMES.index(best)


def run(out,private,models,tasks,u,w,roles,prov,ii,confirmed):
    import os
    g=candidate()
    extra=os.environ.get('FACTOR_FOLLOWUP')
    if extra:
        g=-1 if extra=='replay' else NAMES.index(extra)
    suffix='_'+extra if extra else ''
    label='replay' if g<0 else NAMES[g]
    print('testing',label,flush=True)
    with np.load(SOURCE/'acc_private.npz') as d,np.load(CACHE/'reference_embeddings_private.npz') as ref:
        raw=d['acc'];vm=d['valid'];users=d['user'];words=d['word'];order=d['ordinal'][ii];idx=ref['indices'];rv=ref['embeddings']
    assert not np.isin(idx,ii).any()
    def first(uid,v):
        hit=np.flatnonzero((u==uid)&(w==v))
        return hit[np.argsort(order[hit])[:3]]
    reg=np.array([[i for v in GALLERIES['both_alt_zh'] for i in first(uid,v)] for uid in ev.USERS])
    _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],EN+ZH)]
    splits=[('dev',str(v),np.flatnonzero(np.isin(w,[a for a in DEV if a!=v])),np.flatnonzero(w==v)) for v in DEV]+[('history','all',cal,q)]
    assert all(not set(w[reg].ravel())&set(w[np.r_[c,t]]) and not set(w[c])&set(w[t]) for _,_,c,t in splits)
    rows=[]
    for seed in ev.SEEDS:
        sp={}
        for f,held in enumerate(FOLDS):
            seed_dir=private/f'seed{seed}'
            with np.load(seed_dir/f'targets_fold{f}_private.npz') as m:
                assert np.array_equal(m['indices'],idx)
                mask=m['mask'].astype(bool);y=m['target'].copy(); donor=m['P4_donor']; batches=m['batches']
                assert not np.isin(words[idx][batches],held).any() and len(batches)==500
                assert np.all(users[idx][donor[mask]]!=users[idx][mask]) and np.array_equal(words[idx][donor[mask]],words[idx][mask])
                y[:,GROUP==g]=y[donor][:,GROUP==g]
            norm=np.load(CACHE/f'normalization_fold{f}_private.npz')
            def inputs(ids):
                return torch.tensor((raw[ids]-norm['mean'][None,:,None])/norm['std'][None,:,None])
            torch.manual_seed(seed)
            model=Predictor('P3')
            meta=json.loads((ROOT/f'outputs/vr261201_audio_prediction_revisit/seed{seed}'/f'predictor_fold{f}_P3_training_public.json').read_text())
            assert tensor_hash(model.state_dict())==meta['initial_sha256']
            x=inputs(idx);valid=torch.tensor(vm[idx]);target=torch.tensor(y);sup=torch.tensor(mask)
            opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
            model.train()
            for batch in batches:
                opt.zero_grad()
                loss=grouped_huber(model(x[batch],valid[batch]),target[batch],sup[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                opt.step()
            fit=np.isin(words[idx],held)
            ht=ev.unit(ev.forward(model,x[fit],valid[fit]))
            he=ev.unit(ev.forward(model,inputs(ii),torch.tensor(vm[ii])))
            train=ev.unit(np.concatenate([rv[f][fit],.5*ht],1))
            test=ev.unit(np.concatenate([models['ACC'][f,seed],.5*he],1))
            sp[f]=space(train,test,users[idx][fit],words[idx][fit])
            print('trained',seed,f,flush=True)
        base=training_spaces(private,'P3',{k:z for k,z in models['P3'].items() if k[1]==seed})
        for name,spaces in [('true',base),('wrong_group',sp)]:
            score=make_scorer(spaces,{f:{} for f in spaces},reg,'dual')
            for stage,word,c,t in splits:
                cut=threshold(score(c),u[c],'far5');scores=score(t)
                for j,uid in enumerate(ev.USERS):
                    if uid!=5:rows.append(dict(arm=name,stage=stage,word=word,seed=seed,user=int(uid),**independent_metrics(u[t]==uid,scores[:,j],cut)))
        write_json(OUT/('confirmation_results'+suffix+'.json'),dict(group=label,completed_seeds=sorted({r['seed'] for r in rows}),per_user=rows,summary={s:{a:aggregate([r for r in rows if r['stage']==s and r['arm']==a]) for a in ('true','wrong_group')} for s in ('dev','history')}))


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):ev.run(coverage_confirmation=True,coverage_runner=run)
