"""Summarize prefix-enrollment costs for nine targets using all ten score columns."""
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/vr261203_acoustic_information_decomposition'
SEEDS = (42,43,44)
USERS = (1,2,3,4,6,7,8,9,10)
METRICS = ('EER','HTER','FAR','FRR','AUC')
LABELS = {'D0':'完整 Audio 监督','D12':'同容量纯 ACC'}
SAMPLES = (12,8,4)


def run():
    results, users = {}, {}
    for arm in LABELS:
        bundles = [json.loads((OUT/f'cost_{arm}_seed{s}_public.json').read_text()) for s in SEEDS]
        for seed,bundle in zip(SEEDS,bundles):
            assert bundle['seed'] == seed and len(bundle['rows']) == 150
            reference = json.loads((OUT/f'{arm}_seed{seed}_public.json').read_text())
            replay = [{k:v for k,v in row.items() if k!='K'} for row in bundle['rows'] if row['K']==12]
            assert replay == reference['rows'], (arm,seed,'K12 replay')
        rows = [r for b in bundles for r in b['rows']]
        for stage in ('dev','history'):
            results.setdefault(stage,{})[arm] = {}
            for k in SAMPLES:
                selected = [r for r in rows if r['stage']==stage and r['K']==k]
                per_user = np.array([[np.mean([r[m] for r in selected if r['user']==u])
                                      for m in METRICS] for u in USERS])
                users[stage,arm,k] = per_user
                results[stage][arm][k] = dict(macro=per_user.mean(0).tolist(),
                    per_user=per_user.tolist(), per_seed=[
                        [float(np.mean([r[m] for r in selected if r['user'] in USERS and r['seed']==s]))
                         for m in METRICS] for s in SEEDS])
    rng = np.random.default_rng(261203)
    draws = rng.integers(len(USERS),size=(10000,len(USERS)))
    signs = np.array(list(itertools.product((-1,1),repeat=len(USERS))))
    report = ['# 降低四词注册样本数的敏感性实验','',
              '在各人相同四个注册词内按原录制顺序每词取前三、前二或首条。'
              '主统计为九个目标用户，保留十人模板与冒充者池。每个注册预算的阈值用原校准集重锁。'
              '注册与查询均只使用 ACC。固定三个种子、相同查询和评分后端。K12 已逐用户复现存档。',
              '固定前缀设计测量减少窗口数量对认证的影响。采集总时长和减少注册词数量需另行测量。','']
    for stage, name in [('dev','开发词'),('history','历史查询词')]:
        report.extend([f'## {name}','','| 方法 | 每人注册窗 | EER % | HTER % | FAR % | FRR % | AUC |',
                       '|---|---:|---:|---:|---:|---:|---:|'])
        for k in SAMPLES:
            for arm,label in LABELS.items():
                row=results[stage][arm][k]
                e,h,a,r,auc=row['macro']
                report.append(f'| {label} | {k} | {100*e:.2f} | {100*h:.2f} | {100*a:.2f} | {100*r:.2f} | {auc:.4f} |')
            d=users[stage,'D12',k][:,1]-users[stage,'D0',k][:,1]
            results[stage].setdefault('Audio_minus_ACC',{})[k]=dict(
                HTER_benefit=float(d.mean()), ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                descriptive_p=float(np.mean(abs((signs*d).mean(1))>=abs(d.mean())-1e-12)))
        report.append('')
    (OUT/'registration_cost_report.md').write_text('\n'.join(report),encoding='utf-8')
    (OUT/'registration_cost_public.json').write_text(json.dumps(dict(
        seeds=SEEDS, target_users=USERS, registration_words=[20,21,22,35], metrics=METRICS,
        results=results, clearance='anonymous user and seed aggregates', K12_replay='exact'),
        ensure_ascii=False,separators=(',',':')),encoding='utf-8')


if __name__ == '__main__':
    run()
