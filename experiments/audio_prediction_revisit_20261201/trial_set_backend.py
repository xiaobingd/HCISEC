"""Query-conditioned scoring against a set of ACC enrollment repetitions."""
import json

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch import nn
from torch.nn import functional as F

from context import CACHE, FOLDS, SOURCE, sha
from evaluate import metrics
from evaluate_word_transfer import ARMS, USERS, cos, margin, unit
from optimize_three_member_backend import tail
from statistics import paired
from verify import independent_metrics

VARIANTS = ['attention_bce', 'mean_tail', 'attention_tail']
KEYS = ['EER', 'HTER', 'FAR', 'FRR', 'FRR_at_query_FAR5']
STEPS = 480


def settings(rank_adapter=False, rank_calibration=False):
    config = dict(
        training='original 12-word pool only; each fold trains score network on its four encoder-held words; two support words and two disjoint query words',
        architecture='four per-repeat similarities/consistency features -> 16-dimensional token MLP -> two query-conditioned attention pools or uniform mean -> 16-dimensional MLP -> bounded cosine residual +/- .12',
        variants=VARIANTS, seed=42, steps=STEPS, learning_rate=.002, weight_decay=.01,
        episode_registration_counts=[4,6,8], cohort_users=10,
        bce='temperature .10, balanced genuine/impostor soft error using detached episode impostor Q95',
        tail_loss='BCE + 0.5 softplus-ranking loss between lowest 25% genuine and highest 10% impostor margins; rank gap .04',
        gate='P3 development: strictly lower FRR and FAR than frozen centroid, EER <= centroid+0.15 pp; select lower HTER if more than one passes',
        formal='frozen centroid always for error diagnosis; only passing architecture promoted to exploratory 913-window comparison with matched controls',
        fixed_query_FAR_ROC='descriptive evaluation only, never used to choose thresholds', evaluation_audio=False,
    )
    if rank_adapter:
        config.update(architecture='per-space shared low-rank residual embedding adapter, D->8->D, displacement capped at .15 before renormalization; prototype ranking loss',
                      variants=['rank_adapter'],steps=160,tail_loss='mean softplus(0.10 + strongest competitor minus genuine score)/.10 plus embedding residual regularization')
    if rank_calibration:
        config.update(variants=['rank_adapter'], threshold_followup='one 4% calibration tail for frozen rank adapter; centroid at both 4% and original 5%; require reduction in both actual development FAR and FRR against 5% centroid before historical query evaluation', frozen_rank_weights=True)
    return config


class TrialBackend(nn.Module):
    def __init__(self, attentive):
        super().__init__()
        self.attentive=attentive
        self.token=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,16),nn.GELU())
        self.weight=nn.Linear(16,2)
        self.project=nn.Sequential(nn.Linear(32,16),nn.GELU(),nn.Linear(16,1))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self,tokens,centroid):
        hidden=self.token(tokens)
        if self.attentive:
            attention=self.weight(hidden).softmax(dim=-2)
            pooled=torch.einsum('...td,...th->...hd',hidden,attention).flatten(-2)
        else:
            mean=hidden.mean(-2)
            pooled=torch.cat([mean,mean],dim=-1)
        return centroid+.12*self.project(pooled).squeeze(-1).tanh()


class RankAdapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection=nn.Sequential(nn.Linear(width,8,bias=False),nn.Tanh(),nn.Linear(8,width,bias=False))
        nn.init.zeros_(self.projection[-1].weight)

    def forward(self,z):
        displacement=self.projection(z)
        displacement=displacement*(.15/displacement.norm(dim=-1,keepdim=True).clamp_min(.15))
        return F.normalize(z+displacement,dim=-1)


def pieces(z,reg,indices):
    q=z[indices]; gallery=z[reg]
    def repeat_cos(a,b):
        return np.einsum('nd,ukd->nuk',a,b,optimize=False)
    fused=repeat_cos(q,gallery)
    a=repeat_cos(unit(q[:,:192]),unit(gallery[:,:,:192]))
    b=repeat_cos(unit(q[:,192:]),unit(gallery[:,:,192:])) if z.shape[1]>192 else np.zeros_like(a)
    consistency=(gallery*(gallery.sum(1,keepdims=True)-gallery)).sum(-1)/(gallery.shape[1]-1)
    tokens=np.stack([fused,a,b,np.broadcast_to(consistency,fused.shape)],axis=-1)
    return torch.from_numpy(tokens.astype('float32')),cos(q,unit(gallery.mean(1)))


def episodes(private,arm,rank_adapter=False):
    d=np.load(SOURCE/'acc_private.npz');cached=np.load(CACHE/'reference_embeddings_private.npz');ii=cached['indices'];u,w=d['user'][ii],d['word'][ii];base=cached['embeddings'].astype(float)
    rng=np.random.default_rng(421202)
    pool=[]
    for fold,held in enumerate(FOLDS):
        z=base[fold]
        if arm!='ACC':
            data=np.load(private/'seed42'/f'predictions_fold{fold}_private.npz');assert np.array_equal(data['indices'],ii)
            z=unit(np.concatenate([z,.5*unit(data[arm])],1))
        for step in range(60):
            order=rng.permutation(held);count=2+step%3
            reg=np.array([[k for word in order[:2] for k in rng.choice(np.flatnonzero((u==uid)&(w==word)),count,replace=False)] for uid in USERS]);q=np.flatnonzero(np.isin(w,order[2:]))
            assert not np.isin(reg,q).any() and set(w[q])==set(order[2:])
            truth=torch.from_numpy(u[q,None]==USERS)
            if rank_adapter:
                pool.append((fold,torch.from_numpy(z[reg].astype('float32')),torch.from_numpy(z[q].astype('float32')),truth))
            else:
                tokens,centroid=pieces(z,reg,q)
                pool.append((tokens,torch.from_numpy(centroid.astype('float32')),truth))
    return pool


def fit(private,arm,variant,training):
    torch.manual_seed(42);model=TrialBackend(variant!='mean_tail')
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    rng=np.random.default_rng(120242);order=np.concatenate([rng.permutation(len(training)) for _ in range(3)])[:STEPS]
    traces=[]
    for step,episode in enumerate(order):
        tokens,base,truth=training[episode];optimized=model(tokens,base)
        eye=torch.eye(10,dtype=torch.bool)
        competitor=optimized[:,None,:].masked_fill(eye[None,:,:],-torch.inf).amax(-1)
        value=optimized-competitor;genuine,impostor=value[truth],value[~truth];cut=torch.quantile(impostor.detach(),.95)
        bce=(F.softplus((cut-genuine)/.10).mean()+F.softplus((impostor-cut)/.10).mean())/2
        loss=bce
        if variant.endswith('tail'):
            low=genuine.topk(max(1,len(genuine)//4),largest=False).values
            high=impostor.topk(max(1,len(impostor)//10)).values
            ranking=F.softplus((high[:,None]-low[None,:]+.04)/.10).mean()
            loss=loss+.5*ranking
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        if step%120==0 or step==STEPS-1:traces.append(dict(step=step+1,loss=float(loss.detach()),episode=int(episode)))
    assert all(np.isfinite(x['loss']) for x in traces)
    path=private/f'set_backend_{arm}_{variant}_private.pt'
    torch.save(model.state_dict(),path)
    return model.eval(),dict(arm=arm,variant=variant,sha256=sha(path),parameters=sum(p.numel() for p in model.parameters()),training_episodes=len(training),trace=traces)


def aggregate(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in KEYS}


def fit_rank_adapter(private,arm):
    training=episodes(private,arm,rank_adapter=True);models={};audit=[]
    for fold in range(3):
        pool=[(g,q,y) for f,g,q,y in training if f==fold]
        torch.manual_seed(42)
        model=RankAdapter(pool[0][1].shape[-1]);optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        rng=np.random.default_rng(120242);order=np.concatenate([rng.permutation(len(pool)) for _ in range(3)])[:160]
        traces=[]
        for step,i in enumerate(order):
            gallery,query,truth=pool[i];reg=model(gallery);q=model(query)
            scores=q @ F.normalize(reg.mean(1),dim=-1).T
            genuine=scores[truth];hard=scores.masked_fill(truth,-torch.inf).amax(1)
            loss=F.softplus((hard-genuine+.10)/.10).mean()+.25*(q-query).square().sum(-1).mean()
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            if step%40==0 or step==159:traces.append(dict(step=step+1,loss=float(loss.detach())))
        assert all(np.isfinite(x['loss']) for x in traces)
        path=private/f'rank_adapter_{arm}_fold{fold}_private.pt';torch.save(model.state_dict(),path)
        models[fold]=model.eval();audit.append(dict(arm=arm,fold=fold,variant='rank_adapter',sha256=sha(path),parameters=sum(p.numel() for p in model.parameters()),training_episodes=len(pool),trace=traces))
    return models,audit


def run_trial(out,private,models,tasks,u,w,roles,provenance,rank_adapter=False,rank_calibration=False):
    learned={}; training_audit=[]
    variants=['rank_adapter'] if rank_adapter else VARIANTS
    def train(arm,variant):
        if variant=='rank_adapter':
            if rank_calibration and arm=='P3':
                prior=json.loads((out.parent/'rank_adapter_3member/results_public.json').read_text(encoding='utf-8'))
                adapters={}
                for row in prior['training']:
                    fold=row['fold'];path=private/f'rank_adapter_{arm}_fold{fold}_private.pt'
                    assert row['arm']==arm and sha(path)==row['sha256']
                    model=RankAdapter(models[arm][fold,42].shape[-1]);model.load_state_dict(torch.load(path,weights_only=True));adapters[fold]=model.eval()
                assert sorted(adapters)==[0,1,2]
                learned[arm,variant]=adapters;training_audit.extend(prior['training'])
            else:
                learned[arm,variant],audit=fit_rank_adapter(private,arm);training_audit.extend(audit)
        else:
            learned[arm,variant],audit=fit(private,arm,variant,episodes(private,arm));training_audit.append(audit)
    for variant in variants:
        train('P3',variant)
        print('TRAINED_BACKEND',variant,flush=True)

    def extract(arm,variant,reg,index):
        values=[]
        with torch.inference_mode():
            for (fold,_seed),z in models[arm].items():
                if variant in ['centroid','centroid_4']:values.append(cos(z[index],unit(z[reg].mean(1))))
                elif variant=='rank_adapter':
                    adapter=learned[arm,variant][fold]
                    q=adapter(torch.tensor(z[index],dtype=torch.float32)).numpy().astype(float)
                    g=adapter(torch.tensor(z[reg],dtype=torch.float32)).numpy().astype(float)
                    values.append(cos(q,unit(g.mean(1))))
                else:
                    tokens,centroid=pieces(z,reg,index); adjusted=learned[arm,variant](tokens,torch.from_numpy(centroid.astype('float32'))).numpy().astype(float)
                    assert np.max(np.abs(adjusted-centroid))<.120001
                    values.append(adjusted)
        return margin(np.mean(values,axis=0))

    replay_error=0.
    def score_block(configurations,phase):
        nonlocal replay_error
        locked={}; plans=[]
        for task,reg,cal,q in tasks:
            if (phase=='formal')!=(task=='formal'):continue
            for arm,variant in configurations:
                s=extract(arm,variant,reg,cal)
                impostors=s[u[cal,None]!=USERS]
                target=.04 if rank_calibration and variant!='centroid' else .05
                cutoff=tail(impostors) if target==.05 else np.quantile(impostors,1-target,method='higher')
                cut=float(np.nextafter(cutoff,np.inf))
                assert (impostors>=cut).mean()<=target
                locked[f'{task}_{arm}_{variant}']=cut;plans.append((task,arm,variant,reg,q,cut))
        study='rank_calibration' if rank_calibration else ('rank' if rank_adapter else 'set')
        lock_path=private/f'three_member_{study}_{phase}_thresholds_private.npz'
        np.savez_compressed(lock_path,**locked)
        (out/f'{phase}_threshold_lock_public.json').write_text(json.dumps(dict(sha256=sha(lock_path),rules=len(locked)),indent=2),encoding='utf-8')
        rows=[];diagnostic=[]
        for task,arm,variant,reg,q,cut in plans:
            value=extract(arm,variant,reg,q)
            subsets={'dev':np.ones(len(q),bool)} if phase=='dev' else {'formal_all':np.ones(len(q),bool),'formal_english':np.isin(w[q],roles['short']+roles['long']),**{k:np.isin(w[q],v) for k,v in roles.items()}}
            for section,mask in subsets.items():
                for i,uid in enumerate(USERS):
                    truth=u[q[mask]]==uid; scores=value[mask,i]; measured=metrics(truth,scores,cut); verified=independent_metrics(truth,scores,cut)
                    replay_error=max(replay_error,*(abs(measured[k]-verified[k]) for k in verified))
                    fpr,tpr,_=roc_curve(truth,scores,drop_intermediate=False)
                    rows.append(dict(task=task,section=section,arm=arm,variant=variant,user=int(uid),FRR_at_query_FAR5=float(1-tpr[fpr<=.05].max()),**measured))
                if phase=='formal' and arm=='P3' and variant=='centroid':
                    for word in np.unique(w[q[mask]]):
                        hit=mask&(w[q]==word); own=value[np.flatnonzero(hit),u[q[hit]]-1]; missed=own<cut
                        diagnostic.append(dict(section=section,word=int(word),queries=len(own),rejected=int(missed.sum()),rejected_rank_first=int((missed&(own>0)).sum()),rejected_tied_or_ranked_lower=int((missed&(own<=0)).sum())))
                    for uid in USERS:
                        hit=mask&(u[q]==uid);own=value[hit,uid-1];missed=own<cut
                        diagnostic.append(dict(section=section,user=int(uid),queries=len(own),rejected=int(missed.sum()),rejected_rank_first=int((missed&(own>0)).sum()),rejected_tied_or_ranked_lower=int((missed&(own<=0)).sum())))
        return rows,diagnostic

    baselines=['centroid','centroid_4'] if rank_calibration else ['centroid']
    drows,_=score_block([('P3',v) for v in baselines+variants],'dev')
    dev={v:aggregate([r for r in drows if r['variant']==v]) for v in baselines+variants}
    baseline=dev['centroid']
    eligible=[v for v in variants if dev[v]['FRR']<baseline['FRR'] and dev[v]['FAR']<baseline['FAR'] and dev[v]['EER']<=baseline['EER']+.0015]
    winner=min(eligible,key=lambda v:dev[v]['HTER']) if eligible else None
    selection=dict(development=dev,passed=eligible,selected=winner)
    (out/'development_selection_public.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    print('SET_BACKEND_DEVELOPMENT',json.dumps(selection),flush=True)
    configurations=[(arm,v) for arm in ARMS for v in baselines]
    if winner:
        for arm in ARMS:
            if arm!='P3':
                train(arm,winner)
            configurations.append((arm,winner))
    frows,diagnostic=score_block(configurations,'formal')
    old=json.loads((out.parent/'efficiency_and_roc/results_public.json').read_text(encoding='utf-8'))
    rows=[];comparisons=[]
    for section in ['formal_all','formal_english','short','long','chinese']:
        subset=[r for r in frows if r['section']==section]
        for arm,variant in configurations:
            aggregate_row=aggregate([r for r in subset if r['arm']==arm and r['variant']==variant])
            if variant=='centroid':
                check=next(r for r in old['summary'] if r['section']==section and r['arm']==arm and r['mode']=='three_members')
                assert all(abs(aggregate_row[k]-check[k])<1e-12 for k in ['EER','FAR','FRR','HTER'])
            rows.append(dict(section=section,arm=arm,variant=variant,**aggregate_row))
        if winner:
            comparisons.extend(dict(section=section,**r) for r in paired([r for r in subset if r['arm']=='P3'],'variant',winner,baselines,KEYS))
    assert replay_error<1e-10
    result=dict(selection=selection,formal_summary=rows,diagnostic=diagnostic,per_user=drows+frows,training=training_audit,paired_formal=comparisons,independent_metric_max_error=replay_error,provenance=provenance)
    (out/'results_public.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print('SET_BACKEND_COMPLETE',json.dumps([r for r in rows if r['section']=='formal_all']),flush=True)
