"""Validate the frozen TDNN replay and summarize personalized CycleGAN K8 trials."""
import argparse
import json
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parents[2]/'outputs'
OUT=BASE/'vr_personal_cycle_multiscale_joint'
ARCHIVE=BASE/'vr261203_acoustic_information_decomposition'
ARMS={'ACC':'纯 ACC','personal_cycle':'个人 CycleGAN',
      'multiscale_audio':'多尺度 TDNN + Audio','joint':'多尺度 TDNN + Audio + 个人 CycleGAN'}
METRICS=('EER','FAR','FRR','HTER','AUC')
SEEDS=(42,43,44)


def main(partial=False):
    found=[s for s in SEEDS if (OUT/f'seed{s}_public.json').is_file()]
    if not partial:
        assert found==list(SEEDS)
    if not found:
        print('No complete seed yet')
        return
    rows,coverage=[],[]
    max_replay=0.
    for seed in found:
        saved=json.loads((OUT/f'seed{seed}_public.json').read_text())
        assert len(saved['rows'])==200 and saved['k8_history_queries']==647
        rows+=saved['rows']
        coverage.append(saved['valid_registration_pairs'])
        old=json.loads((ARCHIVE/f'multiscale_cost_D0_seed{seed}_public.json').read_text())
        lookup={(r['stage'],r['word'],r['user']):r for r in saved['rows'] if r['arm']=='multiscale_audio'}
        for r in old['rows']:
            if r['K']!=8:
                continue
            v=lookup[r['stage'],r['word'],r['user']]
            max_replay=max(max_replay,*[abs(v[m]-r[m]) for m in METRICS])
    assert all(v==coverage[0] for v in coverage)
    lines=['# 多尺度 TDNN 与个人化 CycleGAN 的匹配四组对照','',
           f'完整种子 {found}。四词 K8，历史查询647窗，按原233校准窗锁定阈值。'
           '共享多尺度 TDNN 使用原500步批次重放。个人化轻量 CycleGAN 从冻结共享模型出发，'
           '每个身份仅在本人的配对注册窗上做25步低学习率微调，使用配对和循环 L1。'
           '联合两分支的总权重与单分支一致。校准与查询只使用 ACC。'
           '纯 ACC 和多尺度分支注册只用 ACC，个人化两组注册用配对 Audio 与 ACC。','']
    summary=[]
    rng=np.random.default_rng(261204)
    for stage in ('dev','history'):
        for size in (10,9):
            users=[u for u in range(1,11) if size==10 or u!=5]
            draws=rng.integers(0,size,(10000,size))
            lines.extend([f'## {stage} · {size} 目标用户','',
                         '| 方法 | EER | FAR | FRR | HTER | AUC |',
                         '|---|---:|---:|---:|---:|---:|'])
            values={}
            for arm,label in ARMS.items():
                chosen=[r for r in rows if r['stage']==stage and r['arm']==arm]
                z=np.array([[np.mean([r[m] for r in chosen if r['user']==u]) for m in METRICS] for u in users])
                values[arm]=z
                e,f,r,h,auc=z.mean(0)
                lines.append(f'| {label} | {100*e:.2f}% | {100*f:.2f}% | {100*r:.2f}% | {100*h:.2f}% | {auc:.4f} |')
            contrasts=[]
            for arm in ('ACC','personal_cycle','multiscale_audio'):
                d=values[arm]-values['joint']
                contrasts.append(dict(base=arm,benefit=d.mean(0).tolist(),
                               user95=np.quantile(d[draws].mean(1),[.025,.975],axis=0).tolist()))
            summary.append(dict(stage=stage,target_count=size,users=users,
                   per_user={a:v.tolist() for a,v in values.items()},joint_contrasts=contrasts))
            lines.append('')
    lines.extend([f'有效配对注册窗总数 {sum(coverage[0])}/80。TDNN 对上一版逐用户逐种子的五项指标最大绝对差 {max_replay:.8g}。'
                  '九目标统计仍包含 U05 的冒充者试次。运行校准及开发词按对应方案独立，历史池曾在先前实验中查看。'])
    reference=json.loads((BASE/'vr_cycle_matched_cpu/k8_public.json').read_text())['rows']
    shared_contrasts=[]
    for cell in summary:
        if cell['stage']!='history':
            continue
        users=cell['users']
        shared=np.array([[np.mean([r[m] for r in reference if r['arm']=='cycle_input'
                                and r['seed'] in found and r['user']==u]) for m in METRICS] for u in users])
        d=shared-np.array(cell['per_user']['personal_cycle'])
        draws=rng.integers(0,len(users),(10000,len(users)))
        ci=np.quantile(d[draws].mean(1),[.025,.975],axis=0)
        shared_contrasts.append(dict(targets=len(users),benefit=d.mean(0).tolist(),CI95=ci.tolist()))
        lines.append(f'历史 {len(users)} 目标上，个人化相对归档共享 CycleGAN 的同协议 K8 HTER '
                     f'改善 {100*d.mean(0)[3]:.3f} 个百分点，用户配对95%区间为 '
                     f'{100*ci[0,3]:.3f} 至 {100*ci[1,3]:.3f}。')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (OUT/'summary_public.json').write_text(json.dumps(dict(seeds=found,metrics=METRICS,summary=summary,
                     valid_registration_pairs=coverage[0],max_TDNN_replay_metric_difference=max_replay,
                     matched_shared_minus_personal_history=shared_contrasts,
                     per_user_seed=rows),ensure_ascii=False,separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    main(p.parse_args().partial)
