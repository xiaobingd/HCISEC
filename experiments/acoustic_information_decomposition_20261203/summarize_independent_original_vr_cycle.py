"""Score independently trained owners on pooled same-word K3 trials."""
import argparse
import json
import itertools

import numpy as np
from sklearn.metrics import roc_curve

import independent_original_vr_cycle as exp

METHODS=('ACC','independent_input','independent_cycle')
METRICS=('eer','far','frr','hter','auc')


def run(steps):
    out=exp.OUT
    bundles=[json.loads((out/f'owner{u:02}_n{steps}_public.json').read_text())
             for u in exp.replay.USERS]
    assert all(b['train_pairs']==208 and not b['shared_initialization'] and
               not b['registration_audio'] and not b['query_audio'] for b in bundles)
    raw=[]
    for u in exp.replay.USERS:
        with np.load(out/f'owner{u:02}_n{steps}_scores_private.npz') as f:
            raw.append({k:f[k] for k in f.files})
    y=raw[0]['users']
    c=int(raw[0]['calibration_count'])
    assert c==80 and len(y)-c==120 and all(np.array_equal(r['users'],y) for r in raw)
    truth=y[:,None]==np.arange(1,11)
    rows=[]
    calibration={}
    for arm in METHODS:
        score=np.column_stack([r[arm] for r in raw])
        impostors=score[:c][~truth[:c]]
        cut=np.nextafter(np.quantile(impostors,.95,method='higher'),np.inf)
        cal_far=float(np.mean(impostors>=cut))
        assert cal_far<=.05
        calibration[arm]=cal_far
        for j,u in enumerate(exp.replay.USERS):
            m=exp.replay.metrics(score[c:,j],truth[c:,j],cut)
            rows.append(dict(user=u,method=arm,**m))
    lines=['# 原始结构的十人独立 CycleGAN · CPU 先导','',
           f'十人分别随机初始化，任何生成器和判别器都不继承共享参数。每人只用本人的208条配对'
           f'训练候选，固定 {steps} 步、batch 2，按比例压缩原动态损失的阶段。先导目标是打通每人独立路径。'
           '输入取原始三轴功率之和及配对 Audio Mel，然后适配到40×32。模型参数结构和'
           'WGAN-GP 及相应配对、循环、特征匹配约束沿用早期源代码。没有完成原350轮预算。','',
           '严格同词使用四个不同词各自的K3 RBF，每个声明按相同词构建注册正负样本。'
           '按用户合并四词的历史查询和冒充分数。校准80窗、查询120窗，独立分片且不进入生成训练。'
           '每组用同一十目标冒充池的95分位规则锁阈值。注册和查询只用 ACC。','']
    rng=np.random.default_rng(261204)
    results=[]
    for n in (10,9):
        users=[u for u in exp.replay.USERS if n==10 or u!=5]
        lookup={}
        lines.extend([f'## {n} 目标用户','',
              '| 方法 | EER | FAR | FRR | HTER | AUC |','|---|---:|---:|---:|---:|---:|'])
        for arm in METHODS:
            z=np.array([[next(r[m] for r in rows if r['user']==u and r['method']==arm)
                         for m in METRICS] for u in users])
            lookup[arm]=z
            e,a,r,h,c_auc=z.mean(0)
            lines.append(f'| {arm} | {100*e:.2f}% | {100*a:.2f}% | {100*r:.2f}% | {100*h:.2f}% | {c_auc:.4f} |')
        draws=rng.integers(0,n,(10000,n))
        signs=np.array(list(itertools.product([-1,1],repeat=n)))
        paired=[]
        for arm in METHODS[1:]:
            delta=lookup['ACC']-lookup[arm]
            d=delta[:,0]
            paired.append(dict(arm=arm,ACC_minus_method=delta.mean(0).tolist(),
                          user95=np.quantile(delta[draws].mean(1),[.025,.975],axis=0).tolist(),
                          EER_signflip_p=float(np.mean(abs((d*signs).mean(1))>=abs(d.mean())-1e-12))))
        results.append(dict(n=n,macro={a:z.mean(0).tolist() for a,z in lookup.items()},paired=paired))
        lines.append('')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    exp.replay.write(out/'summary_public.json',dict(steps=steps,paired_candidates_per_owner=208,
        used_unique_pairs_per_owner=min(208,2*steps),members=10,calibration_windows=80,queries=120,
        metrics=METRICS,calibration_FAR=calibration,summary=results,per_user=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=24)
    run(p.parse_args().steps)
