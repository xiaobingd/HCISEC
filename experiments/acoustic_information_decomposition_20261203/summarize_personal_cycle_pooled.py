"""Pool the 11 same-word query score sets before measuring verification error."""
import json
from pathlib import Path

import numpy as np

import personal_cycle_strict_sameword as study
from verify import independent_metrics
from matched_k12_coverage import write_json

OUT=study.OUT/'pooled'
ARMS={'ACC':'纯 ACC','shared':'共享 CycleGAN','personal':'个人 CycleGAN'}
USERS=np.arange(1,11)
SEEDS=(42,43,44)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    prior=json.loads((study.OUT/'summary_public.json').read_text(encoding='utf8'))
    rows,batches=[],[]
    max_prior_delta=0.
    for seed in SEEDS:
        paths=sorted(study.OUT.glob(f'word*_seed{seed}_scores_private.npz'))
        assert len(paths)==11,(seed,len(paths))
        values=[]
        for path in paths:
            with np.load(path) as f:
                values.append({k:f[k] for k in f.files})
        q=np.concatenate([v['queries'] for v in values])
        y=np.concatenate([v['query_users'] for v in values])
        assert len(q)==len(np.unique(q))==427
        scores={a:np.concatenate([v[a] for v in values]) for a in ARMS}
        for a,s in scores.items():
            assert s.shape==(427,10) and np.isfinite(s).all()
            for j,u in enumerate(USERS):
                m=independent_metrics(y==u,s[:,j],0.)
                rows.append(dict(seed=seed,arm=a,user=int(u),EER=m['EER'],AUC=m['AUC']))
            for section in prior['summary']:
                compared=next(item for item in section['per_seed_EER'] if item['seed']==seed)['values'][a]
                calc=np.mean([independent_metrics(v['query_users']==u,v[a][:,u-1],0.)['EER']
                              for v in values for u in section['users']])
                max_prior_delta=max(max_prior_delta,abs(compared-calc))
        batches.append((q,y,scores))
    assert all(np.array_equal(q,batches[0][0]) and np.array_equal(y,batches[0][1]) for q,y,_ in batches)
    lines=['# 严格同词 K2 的查询分数混合计算','',
           '注册仍是每人每词两条，查询使用对应同词模板。三组、三种子、11词共用427个查询窗。'
           '这里把不同词的分数先拼接，再逐目标计算 EER 和 AUC，最后按目标与种子等权。'
           '补充提供所有目标试次一起拼接的微平均。全程不按词标准化分数。'
           'U05 仍可出现在查询与冒充者池，九目标口径中仅排除对 U05 身份的声明。',
           'EER 从合并分数曲线得到。独立校准阈值下的 FAR 与 FRR 仍待测量。',
           f'逐词EER按上一版规则重算，结果最大绝对差为 {max_prior_delta:.8g}。','']
    results=[]
    rng=np.random.default_rng(261204)
    for n in (10,9):
        chosen=(USERS!=5) if n==9 else np.ones(10,dtype=bool)
        ids=USERS[chosen]
        sampled=rng.integers(0,n,(10000,n))
        lines.extend([f'## {n} 个目标用户','',
                      '| 方法 | 混词宏 EER | 混词宏 AUC | 全试次微 EER |',
                      '|---|---:|---:|---:|'])
        matrix={}
        micro={}
        for arm,name in ARMS.items():
            user=np.array([[np.mean([r[m] for r in rows if r['arm']==arm and r['user']==u])
                            for m in ('EER','AUC')] for u in ids])
            matrix[arm]=user
            a,b=user.mean(0)
            micro[arm]=float(np.mean([independent_metrics((y[:,None]==ids).ravel(),
                                                score[arm][:,chosen].ravel(),0.)['EER']
                                     for _,y,score in batches]))
            lines.append(f'| {name} | {100*a:.2f}% | {b:.4f} | {100*micro[arm]:.2f}% |')
        contrasts=[]
        for a,b in [('ACC','shared'),('shared','personal'),('ACC','personal')]:
            d=matrix[a][:,0]-matrix[b][:,0]
            ci=np.quantile(d[sampled].mean(1),[.025,.975]).tolist()
            contrasts.append(dict(baseline=a,candidate=b,EER_benefit=float(d.mean()),user95=ci))
        results.append(dict(target_count=n,users=ids.tolist(),macro={a:z.mean(0).tolist() for a,z in matrix.items()},
                            micro_EER=micro,per_user={a:z.tolist() for a,z in matrix.items()},
                            contrasts=contrasts))
        lines.append('')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write_json(OUT/'summary_public.json',dict(seeds=SEEDS,metrics=['EER','AUC'],results=results,
               per_user_seed=rows,query_windows=427,max_wordwise_EER_replay_difference=max_prior_delta))


if __name__=='__main__':
    run()
