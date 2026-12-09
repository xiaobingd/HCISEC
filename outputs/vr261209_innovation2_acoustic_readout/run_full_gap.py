import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(r'D:\Codex\HCISEC')
sys.path.insert(0, str(ROOT/'experiments/acoustic_information_decomposition_20261203'))
import personal_cycle_multiscale_joint as old
from run import grouped_huber, identity_loss, model_for
from types import SimpleNamespace

OUT = ROOT/'outputs/vr261209_innovation2_acoustic_readout'

def extract(model, x, valid):
    result = []
    def collect(module, inputs):
        result.append(inputs[0])
    handle = model.head[0].register_forward_pre_hook(collect)
    try:
        prediction = model(x, valid)
        pooled = result[0]
        return pooled, model.head[:2](pooled), prediction
    finally:
        handle.remove()

def train(seed, x, valid, labels, words, batches, a, mask, arm):
    torch.manual_seed(seed)
    model = model_for('multiscale')
    head = torch.nn.Parameter(torch.randn(10,64))
    params = [*model.parameters(), head]
    optimizer = torch.optim.AdamW(params, lr=.0003, weight_decay=.01)
    for step, b in enumerate(batches,1):
        optimizer.zero_grad()
        _, h, pred = extract(model,x[b],valid[b])
        loss = identity_loss(h,head,labels[b],words[b])
        if arm == 'C' and mask[b].any():
            loss = loss + grouped_huber(pred,a[b],mask[b])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            print(arm,seed,step,float(loss.detach()),flush=True)
    return model

def views(model,x,v):
    result = [[],[],[]]
    with torch.inference_mode():
        for a,b in zip(x.split(32),v.split(32)):
            for dst,z in zip(result,extract(model.eval(),a,b)):
                dst.append(z.numpy())
    return [np.concatenate(z) for z in result]

def run(_out,private,models,tasks,users,words,_roles,_prov,evaluation,_confirmed):
    ev=old.ev
    with np.load(old.SOURCE/'acc_private.npz') as d, np.load(old.CACHE/'reference_embeddings_private.npz') as ref:
        idx,refs=ref['indices'],ref['embeddings']
        raw,valid=d['acc'],d['valid']
        u,w=d['user'][idx],d['word'][idx]
        ordinal=d['ordinal'][evaluation]
    assert len(idx)==621 and not np.intersect1d(idx,evaluation).size
    reg=np.array([[[np.flatnonzero((users==uid)&(words==word)&(ordinal==j))[0]
                   for j in (0,1)] for word in old.study.GALLERY] for uid in ev.USERS])
    _,_,cal,query=tasks[-1]
    query=query[~np.isin(words[query],old.EN+old.ZH)]
    trials=[('history',None,cal,query)]+[('dev',int(word),
        np.flatnonzero(np.isin(words,[v for v in old.DEV if v!=word])),
        np.flatnonzero(words==word)) for word in old.DEV]
    assert (len(cal),len(query),sum(len(q) for _,_,_,q in trials[1:]))==(233,647,197)
    assert all(not np.intersect1d(reg,np.r_[c,q]).size for _,_,c,q in trials)
    all_spaces = {}
    for phase in (('P0','A','B','B128','B39'),('C','D')):
        for seed in (42,43,44):
            path=OUT/f'{phase[0]}_seed{seed}_public.json'
            if False:
                continue
            spaces={arm:{} for arm in phase if arm!='P0'}
            for fold,held in enumerate(old.FOLDS):
                h=np.isin(w,held)
                with np.load(old.CACHE/f'normalization_fold{fold}_private.npz') as n:
                    mean,std=n['mean'][None,:,None],n['std'][None,:,None]
                x=torch.tensor((raw[idx]-mean)/std)
                test=torch.tensor((raw[evaluation]-mean)/std)
                v,tv=torch.tensor(valid[idx]),torch.tensor(valid[evaluation])
                def put(arm,a,b):
                    fuse=lambda ref,z:ev.unit(np.column_stack([ref,.5*ev.unit(z)]))
                    spaces[arm][fold]=old.space(fuse(refs[fold][h],a),fuse(models['ACC'][fold,seed],b),u[h],w[h])
                if phase[0]=='P0':
                    model=model_for('multiscale')
                    model.load_state_dict(torch.load(old.OUT/f'tdnn_s{seed}_f{fold}_private.pt',weights_only=True))
                    p,z,a=views(model,x,v)
                    tp,tz,ta=views(model,test,tv)
                    put('A',a[h],ta)
                    put('B',z[h],tz)
                    put('B128',p[h],tp)
                    pca=PCA(n_components=39,svd_solver='full').fit(z[~h])
                    put('B39',pca.transform(z[h]),pca.transform(tz))
                else:
                    with np.load(private/f'seed{seed}'/f'targets_fold{fold}_private.npz') as d:
                        np.testing.assert_array_equal(d['indices'],idx)
                        mask,batches=d['mask'].astype(bool),d['batches']
                        a=np.where(mask[:,None],d['target'],0)
                    assert len(batches)==500 and not h[batches].any() and not h[mask].any()
                    for arm in phase:
                        model=train(seed,x,v,torch.tensor(u,dtype=torch.long),torch.tensor(w),
                                    batches,torch.tensor(a,dtype=torch.float32),torch.tensor(mask),arm)
                        put(arm,views(model,x[h],v[h])[1],views(model,test,tv)[1])
                print(phase[0],seed,fold,'complete',flush=True)
            if 'P0' in phase:
                spaces['P0']=old.training_spaces(private,'ACC',{k:v for k,v in models['ACC'].items() if k[1]==seed})
            all_spaces.update({(arm,seed): value for arm,value in spaces.items()})
            rows=[]
            for arm,s in spaces.items():
                score=old.study.cost_scorer(s,reg)
                for stage,word,c,q in trials:
                    cutoff=old.threshold(score(c),users[c],'far5')
                    scores=score(q)
                    for j,uid in enumerate(ev.USERS):
                        rows.append(dict(arm=arm,seed=seed,stage=stage,word=word,user=int(uid),
                            **old.independent_metrics(users[q]==uid,scores[:,j],cutoff)))
            pass
            print(path.name,flush=True)

    import content_gap
    content_gap.run(_out,private,models,tasks,users,words,_roles,_prov,evaluation,_confirmed,extra_spaces=all_spaces,output=OUT / "matched_content")

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    with threadpool_limits(4):
        old.ev.run(coverage_confirmation=True,coverage_runner=run)




