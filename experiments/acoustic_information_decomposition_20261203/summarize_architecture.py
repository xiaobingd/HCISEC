"""Compare residual architectures across the same three enrollment budgets."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/vr261203_acoustic_architecture'
SOURCE = ROOT/'outputs/vr261203_acoustic_information_decomposition'
LABELS = {'original':'原 CNN','plain':'普通残差 TDNN','multiscale':'多尺度残差 TDNN'}
ARMS = ('D0','D12')
SEEDS = (42,43,44)
USERS = (1,2,3,4,6,7,8,9,10)
METRICS = ('EER','HTER','FAR','FRR','AUC')


def summarize():
    bundles = {}
    for arch in LABELS:
        prefix = '' if arch=='original' else arch+'_'
        for arm in ARMS:
            bundles[arch,arm] = {}
            for seed in SEEDS:
                path = SOURCE/f'{prefix}cost_{arm}_seed{seed}_public.json'
                if path.exists():
                    b = json.loads(path.read_text(encoding='utf-8'))
                    assert len(b['rows']) == 150
                    bundles[arch,arm][seed] = b
    shared = sorted(set.intersection(*(set(b) for b in bundles.values())))
    print('Completed arms/seeds:',{str(key):list(b) for key,b in bundles.items()})
    if not shared:
        return
    OUT.mkdir(parents=True,exist_ok=True)
    report = ['# 低注册预算下的 ACC 时序编码结构对照','',
              f'匹配种子 {shared}。身份主干冻结，残差分支保持39维输出、原融合权重、训练批次与三词折。'
              '原 CNN 使用上一轮注册成本实验的结果。四词每词取1、2或3窗。'
              '校准阈值按每组重新锁定。U05只从目标统计中移除，保留十人冒充者池。','']
    result, paired, audit = [], [], []
    rng = np.random.default_rng(261203)
    draws = rng.integers(0,9,size=(10000,9))
    for (arch,arm), first in bundles.items():
        for seed,b in first.items():
            for row in b['training']:
                audit.append(dict(architecture=arch,**row))
    for stage,name in [('dev','开发词'),('history','历史查询词')]:
        report.extend([f'## {name}','','| K | 结构 | 监督 | EER % | HTER % | FAR % | FRR % | AUC |',
                       '|---:|---|---|---:|---:|---:|---:|---:|'])
        for k in (12,8,4):
            cells = {}
            for (arch,arm), first in bundles.items():
                rows = [r for seed in shared for r in first[seed]['rows'] if r['stage']==stage and r['K']==k]
                values = np.array([[[np.mean([r[m] for r in rows if r['user']==u and r['seed']==s])
                                    for m in METRICS] for u in USERS] for s in shared])
                per_user = values.mean(0)
                cells[arch,arm] = per_user[:,1]
                e,h,a,r,auc = per_user.mean(0)
                result.append(dict(stage=stage,K=k,arch=arch,arm=arm,macro=[e,h,a,r,auc],
                                   per_user=per_user.tolist(),per_seed=values.mean(1).tolist()))
                label = '完整 Audio' if arm=='D0' else '纯 ACC'
                report.append(f'| {k} | {LABELS[arch]} | {label} | {100*e:.2f} | {100*h:.2f} | {100*a:.2f} | {100*r:.2f} | {auc:.4f} |')
            for arch in ('plain','multiscale'):
                d0 = cells['original','D0']-cells[arch,'D0']
                d12 = cells['original','D12']-cells[arch,'D12']
                against_plain = cells['plain','D0']-cells[arch,'D0']
                diffs = dict(audio_matched=d0, identity_matched=d12, interaction=d0-d12,
                             audio_against_plain=against_plain)
                for contrast,d in diffs.items():
                    paired.append(dict(stage=stage,K=k,arch=arch,contrast=contrast,
                                  HTER_benefit=float(d.mean()),
                                  user95=np.quantile(d[draws].mean(1),[.025,.975]).tolist()))
        report.append('')
    checks = {}
    for row in audit:
        key = row['architecture'],row['seed'],row['fold']
        pair = row['initial_sha256'],row['batch_sha256']
        assert checks.setdefault(key,pair) == pair
    (OUT/'report.md').write_text('\n'.join(report),encoding='utf-8')
    (OUT/'summary_public.json').write_text(json.dumps(dict(
        seeds=shared,users=list(USERS),metrics=METRICS,rows=result,paired_HTER=paired),
        separators=(',',':')),encoding='utf-8')
    (OUT/'training_public.json').write_text(json.dumps(audit,separators=(',',':')),encoding='utf-8')


if __name__ == '__main__':
    summarize()
