"""Summarize matched pooling and frequency-front-end experiments."""
import json
from pathlib import Path

import numpy as np
from summarize_architecture import METRICS, SEEDS, SOURCE, USERS

OUT = Path(__file__).resolve().parents[2]/'outputs/vr261203_acoustic_recent_architecture'
COMPARISONS = (
    ('CNN + Audio','cost_D0','attention_cnn_cost_D0','注意力池化'),
    ('CNN + 纯 ACC','cost_D12','attention_cnn_cost_D12','注意力池化'),
    ('多尺度 TDNN + Audio','multiscale_cost_D0','attention_multiscale_cost_D0','注意力池化'),
    ('频率前端 CNN + Audio','cost_D0','frequency_cnn_cost_D0','局部频带卷积'),
)


def evaluate(prefix, stage, k, seeds):
    rows = []
    for seed in seeds:
        bundle = json.loads((SOURCE/f'{prefix}_seed{seed}_public.json').read_text())
        assert len(bundle['rows']) == 150 and bundle['seed'] == seed
        rows.extend(r for r in bundle['rows'] if r['stage']==stage and r['K']==k)
    by_user_seed = np.array([[[np.mean([r[m] for r in rows if r['seed']==s and r['user']==u])
                            for m in METRICS] for u in USERS] for s in seeds])
    assert np.isfinite(by_user_seed).all()
    return by_user_seed


def run():
    cells={}
    for name, base, new, change in COMPARISONS:
        cells[name] = ([s for s in SEEDS if (SOURCE/f'{new}_seed{s}_public.json').is_file()], base, new, change)
    print({name:v[0] for name,v in cells.items()})
    if not any(v[0] for v in cells.values()):
        return
    OUT.mkdir(parents=True,exist_ok=True)
    bootstrap = np.random.default_rng(261203).integers(0,9,(10000,9))
    lines = ['# 注意力统计池化与局部频带卷积的低预算跨词实验','',
             '查询和注册只用 ACC。四词固定，K12/K8/K4 每词取三、二、一窗。'
             '仍沿用 U05 仅退出目标统计的口径，保留十人冒充者池。'
             '两模型对每个预算用相同流程重锁校准阈值。','',
             '各模型原均值与标准差池化作为对照。候选用四组上下文注意力，'
             '帧权重由一半均匀权重加一半学习权重构成，初始化等价于均匀池化。'
             '共享层、批次、损失、39维读出和分数融合沿用各自的原实验。'
             '注意力增量为 3,156 参数。频率前端将3轴×49频带经局部卷积压到9×16，再投影回原时序 CNN 的输入通道；仍使用均匀池化。'
             '多尺度注意力和频率前端只评估完整 Audio 监督。','',
             '| 词池 | K | 配置 | 种子 | 结构改动 | EER % | HTER % | FAR % | FRR % | AUC |',
             '|---|---:|---|---|---|---:|---:|---:|---:|---:|']
    rows, tests = [], []
    for stage in ('dev','history'):
        for k in (12,8,4):
            for name,(seeds,base,new,change) in cells.items():
                if not seeds:
                    continue
                pair = []
                for pool,prefix in [('原版',base),(change,new)]:
                    values = evaluate(prefix,stage,k,seeds)
                    per_user = values.mean(0)
                    e,h,a,r,auc = per_user.mean(0)
                    lines.append(f'| {stage} | {k} | {name} | {seeds} | {pool} | {100*e:.2f} | {100*h:.2f} | {100*a:.2f} | {100*r:.2f} | {auc:.4f} |')
                    rows.append(dict(stage=stage,K=k,model=name,pool=pool,macro=[e,h,a,r,auc],
                                     per_user=per_user.tolist(),per_seed=values.mean(1).tolist()))
                    pair.append(per_user)
                delta=pair[0]-pair[1]
                tests.append(dict(stage=stage,K=k,model=name,HTER_benefit=float(delta[:,1].mean()),
                                  user95=np.quantile(delta[:,1][bootstrap].mean(1),[.025,.975]).tolist()))
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'summary_public.json').write_text(json.dumps(dict(metrics=METRICS,target_users=USERS,
          completed={n:v[0] for n,v in cells.items()},rows=rows,paired_HTER=tests),
          ensure_ascii=False,separators=(',',':')),encoding='utf-8')


if __name__=='__main__':
    run()
