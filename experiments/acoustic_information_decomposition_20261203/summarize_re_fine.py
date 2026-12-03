"""Summarize RE time compression and Fine local consistency under matched budgets."""
import json
from pathlib import Path

import numpy as np
from summarize_attention import evaluate, SOURCE, METRICS, USERS, SEEDS

OUT = Path(__file__).resolve().parents[2]/'outputs/vr261203_acoustic_re_fine'
COMPARISONS = (
    ('RE 时间下采样','multiscale_cost_D0','redim_time_cost_D0'),
    ('Fine 局部跨词一致性','cost_D0','fine_local_cost_D0'),
)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    draws = np.random.default_rng(261203).integers(0,9,(10000,9))
    lines = ['# ReDimNet2 与 FineSpeaker 思路的轻量 ACC 对照','',
             '三个种子，四个注册词和 K12、K8、K4，单 ACC 窗查询。九目标用户宏平均，'
             'U05 保留在冒充者池。每组沿用校准流程独立锁阈值。两组保留39维完整 Audio 监督。','',
             'RE 使用多尺度 TDNN，对第一块后相邻有效帧做平均，后两块处理半长度序列，'
             '再恢复时间网格后融合。Fine 使用原 CNN，将帧特征分成四段，'
             '用同批异词的整窗特征建身份原型，以0.1权重约束有效片段。推理沿用原整窗池化。','',
             '这两个对照检验选出的机制在本数据上的效果。RE 以原多尺度 TDNN 为配对基线；'
             'Fine 以原 CNN 为配对基线。Fine 的 VAE 和 flow matching 未纳入。','',
             '| 词池 | K | 比较 | 组 | HTER % | FAR % | FRR % | EER % | AUC |',
             '|---|---:|---|---|---:|---:|---:|---:|---:|']
    records, comparisons = [], []
    for name,base,new in COMPARISONS:
        print(name,[s for s in SEEDS if (SOURCE/f'{new}_seed{s}_public.json').exists()])
    for stage in ('dev','history'):
        for k in (12,8,4):
            for name,base,new in COMPARISONS:
                seeds=[s for s in SEEDS if (SOURCE/f'{new}_seed{s}_public.json').exists()]
                if not seeds:
                    continue
                per_user=[]
                for label,prefix in [('原版',base),('改动',new)]:
                    values=evaluate(prefix,stage,k,seeds)
                    user=values.mean(0)
                    per_user.append(user)
                    e,h,a,r,auc=user.mean(0)
                    lines.append(f'| {stage} | {k} | {name} | {label} | {100*h:.2f} | {100*a:.2f} | {100*r:.2f} | {100*e:.2f} | {auc:.4f} |')
                    records.append(dict(stage=stage,K=k,comparison=name,arm=label,seeds=seeds,
                                        macro=[e,h,a,r,auc],per_user=user.tolist(),
                                        per_seed=values.mean(1).tolist()))
                d=per_user[0][:,1]-per_user[1][:,1]
                comparisons.append(dict(stage=stage,K=k,comparison=name,seeds=seeds,
                       HTER_benefit=float(d.mean()),user95=np.quantile(d[draws].mean(1),[.025,.975]).tolist()))
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (OUT/'summary_public.json').write_text(json.dumps(dict(metrics=METRICS,users=USERS,rows=records,
               paired_HTER=comparisons),ensure_ascii=False,separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    run()
