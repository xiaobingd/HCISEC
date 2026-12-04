"""Summarize the strict same-word paired comparisons by recording word and user."""
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[2]/'outputs/vr_personal_cycle_strict_sameword'
ARMS={'ACC':'纯 ACC','shared':'共享 CycleGAN','personal':'个人 CycleGAN'}


def run():
    complete=sorted(OUT.glob('seed*_public.json'))
    if not complete:
        raise RuntimeError('No completed seed')
    rows=[r for path in complete for r in json.loads(path.read_text(encoding='utf8'))]
    seeds=sorted({r['seed'] for r in rows})
    audit=json.loads((OUT/'registration_audit_public.json').read_text())
    assert len(rows)==len(seeds)*audit['words']*10*3
    keys={(r['seed'],r['word'],r['user'],r['arm']) for r in rows}
    assert len(keys)==len(rows)
    replay=json.loads((OUT.parent/'vr_cycle_matched_cpu/calibrated_summary_local.json').read_text(encoding='utf8'))
    previous={(r['seed'],r['word'],r['user'],r['arm']): r['same']
              for r in replay['per_user_seed_word'] if r['stage']=='history' and r['K']==2}
    differences=[abs(r['EER']-previous[r['seed'],r['word'],r['user'],
                 'cycle_input' if r['arm']=='shared' else 'ACC']) for r in rows
                 if r['arm'] in ('ACC','shared')]
    replay_max=max(differences)
    rng=np.random.default_rng(261204)
    lines=['# 最新个人化 CycleGAN 的严格同词 K2 对照','',
           f'完成种子 {seeds}。历史11个词、427个查询窗口，三组试次相同。'
           '同用户同词前两窗注册，剩余窗口查询。注册与查询的 ACC 窗互不重叠，来自同一录制。'
           '个人化使用注册窗范围内的真实配对 Audio，并从共享生成器为每个身份和词重置，做25步配对与循环 L1 微调。'
           '只在注册 Audio 波形范围内读取 PCM，名义时钟映射未独立做物理同步。'
           f'配对可用 {audit["valid"]}/{audit["total"]} 窗。全部组用 ACC 查询。','']
    summary=[]
    for size in (10,9):
        ids=list(range(1,11)) if size==10 else [1,2,3,4,6,7,8,9,10]
        draw=rng.integers(0,size,(10000,size))
        metrics=('EER','AUC')
        table={}
        lines+= [f'## {size} 个目标用户','', '| 方法 | EER | AUC |','|---|---:|---:|']
        for arm,label in ARMS.items():
            z=np.array([[np.mean([r[m] for r in rows if r['user']==u and r['arm']==arm])
                           for m in metrics] for u in ids])
            table[arm]=z
            e,auc=z.mean(0)
            lines.append(f'| {label} | {100*e:.2f}% | {auc:.4f} |')
        paired=[]
        for baseline,new in [('ACC','shared'),('shared','personal'),('ACC','personal')]:
            d=table[baseline][:,0]-table[new][:,0]
            lo,hi=np.quantile(d[draw].mean(1),[.025,.975])
            paired.append(dict(baseline=baseline,candidate=new,EER_reduction=float(d.mean()),
                      user95=[float(lo),float(hi)],users_improved=int((d>0).sum())))
        selected=paired[1]
        lo,hi=selected['user95']
        lines.extend(['',f'个人化相对共享的 EER 改善为 {100*selected["EER_reduction"]:+.3f} 个百分点，'
                        f'用户配对95%区间 {100*lo:+.3f} 至 {100*hi:+.3f}。',''])
        summary.append(dict(target_count=size,users=ids,metrics=metrics,
                     per_user={k:v.tolist() for k,v in table.items()},contrasts=paired,
                     per_seed_EER=[dict(seed=s,values={a:float(np.mean([r['EER'] for r in rows
                                  if r['seed']==s and r['arm']==a and r['user'] in ids]))
                                  for a in ARMS}) for s in seeds]))
    lines.append(f'纯 ACC 和共享分支相对上一轮对应词、用户与种子的 EER 最大绝对差为 {replay_max:.8g}。')
    lines.append('EER 为逐词逐用户试次内计算后等权聚合。本轮未构建个人化的独立同词阈值校准，不报告固定阈值 FAR/FRR。')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (OUT/'summary_public.json').write_text(json.dumps(dict(seeds=seeds,query_windows=427,
                   registration_audit=audit,summary=summary,control_replay_max_EER_difference=replay_max),
                   ensure_ascii=False,separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    run()
