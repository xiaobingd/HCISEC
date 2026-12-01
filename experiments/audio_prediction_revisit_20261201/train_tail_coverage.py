"""Train fold-local residual adapters with a worst-user episodic identity loss."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
import evaluate_word_transfer as evaluator
from trial_set_backend import episodes, RankAdapter
from matched_k12_coverage import make_scorer, training_pairs, write_json
from operating_targets import training_spaces, threshold
from coverage_confirmation import tail_summary
from verify import independent_metrics
from context import DEV, ROOT
from evaluate_word_transfer import USERS

def discriminative_anchor(means,anchor):
    centers=torch.tensor(means,dtype=torch.float32)
    base=torch.tensor(anchor,dtype=torch.float32)
    delta=torch.nn.Parameter(torch.zeros_like(base))
    opt=torch.optim.AdamW([delta],lr=.002,weight_decay=.01)
    labels=torch.arange(10)
    def offset():
        return delta*(.2/delta.norm(dim=1,keepdim=True).clamp_min(.2))
    for step in range(160):
        held=step%4
        reference=F.normalize(centers[:,[i for i in range(4) if i!=held]].mean(1),dim=1)
        p=F.normalize(reference+offset(),dim=1)
        s=F.normalize(centers[:,held],dim=1)@p.T
        ce=F.cross_entropy(16*s,labels,reduction='none')
        loss=(ce.mean()+ce.topk(3).values.mean())/2+.25*offset().square().sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
    return F.normalize(base+offset(),dim=1).detach().numpy().astype(float)

def experiment(out,private,models,tasks,u,w,roles,provenance,ii,confirmation=False):
    output=out.parent/'coverage_tail_training'
    output.mkdir(exist_ok=True)
    design=dict(fit='each fold four held training words; 60 simulated registration episodes',steps=160,lr=.002,seed=42,loss='half mean user softplus ranking and half worst three users; margin .10, temperature .10; perturbation penalty .25',gate='development FAR <=5%, FRR lower than matched frozen model, worst-two FRR lower; identically tested all 10 users',gallery=[20,21,22,35])
    design['followup']='train per-user white-space anchor offsets, angular CE with hardest three users, rotating one held word versus three training support words, 160 AdamW steps .002, displacement cap .20; same development gate for both'
    write_json(output/'protocol_public.json',design)
    pool=episodes(private,'P3',rank_adapter=True)
    adapters={}
    for fold in range(3):
        torch.manual_seed(42)
        net=RankAdapter(231)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        ep=[(g,q,y) for f,g,q,y in pool if f==fold]
        for step,i in enumerate(np.random.default_rng(4212).integers(len(ep),size=160)):
            g,q,y=ep[i]; z=net(q); s=z@F.normalize(net(g).mean(1),dim=-1).T
            losses=F.softplus((s.masked_fill(y,-torch.inf).amax(1)-s[y]+.10)/.10)
            groups=torch.stack([losses[y[:,j]].mean() for j in range(10)])
            loss=(groups.mean()+groups.topk(3).values.mean())/2+.25*(z-q).square().sum(-1).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        adapters[fold]=net.eval()
        torch.save(net.state_dict(),private/f'coverage_tail_fold{fold}_private.pt')
    spaces,means=training_spaces(private,'P3',models['P3'],with_word_centers=True)
    # Residual learned in the unwhitened fusion space. Add its small displacement
    # to each whitened vector, applying the same map to enrollment and anchors.
    def revised(raw,white,net):
        with torch.no_grad(): new=net(torch.tensor(raw,dtype=torch.float32)).numpy()
        return evaluator.unit(white+new-raw)
    new_spaces={f:(raw,revised(raw,z,adapters[f]),a,revised(a,b,adapters[f])) for f,(raw,z,a,b) in spaces.items()}
    reg=np.array([[k for word in design['gallery'] for k in np.flatnonzero((u==uid)&(w==word))[:3]] for uid in USERS])
    assert reg.shape==(10,12)
    edges={f:training_pairs(m) for f,m in means.items()}
    rows=[]
    def assess(name,stage,sp,tasklist):
        score=make_scorer(sp,edges,reg,'dual')
        for t,cal,q in tasklist:
            assert not set(w[reg].ravel())&set(w[np.r_[cal,q]]) and not set(w[cal])&set(w[q])
            cut=threshold(score(cal),u[cal],'far5')
            s=score(q)
            for j,uid in enumerate(USERS):
                rows.append(dict(model=name,stage=stage,task=t,user=int(uid),**independent_metrics(u[q]==uid,s[:,j],cut)))
        return tail_summary([r for r in rows if r['model']==name and r['stage']==stage])
    dev=[(j,np.flatnonzero(np.isin(w,[a for a in DEV if a!=word])),np.flatnonzero(w==word)) for j,word in enumerate(DEV)]
    old=assess('original','dev',spaces,dev);new=assess('trained','dev',new_spaces,dev)
    anchored={f:(raw,z,a,discriminative_anchor(means[f],b)) for f,(raw,z,a,b) in spaces.items()}
    second=assess('discriminative_anchor','dev',anchored,dev)
    tests={};promoted=[]
    for name,score,sp in [('trained',new,new_spaces),('discriminative_anchor',second,anchored)]:
        if score['FAR']<=.05 and score['FRR']<old['FRR'] and score['worst_two_FRR']<old['worst_two_FRR']:
            promoted.append(name)
            _,_,cal,q=tasks[-1];q=q[~np.isin(w[q],[3,9,35,36])]
            tests[name]=assess(name,'historical',sp,[('formal',cal,q)])
    result=dict(original=old,trained=new,discriminative_anchor=second,promoted=promoted,historical=tests,per_user=rows)
    write_json(output/'results_public.json',result)
    print('TAIL_RESULT',json.dumps({k:v for k,v in result.items() if k!='per_user'}),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4): evaluator.run(coverage=True,coverage_runner=experiment)
