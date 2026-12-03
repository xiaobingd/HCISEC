"""Aggregate the fixed historical study by user and apply prespecified comparisons."""
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2]/'outputs/vr261203_acoustic_information_decomposition'
METRICS = ('EER', 'HTER', 'FAR', 'FRR', 'AUC')
ARMS = ('ACC', 'D0', 'D0c', *(f'D{i}' for i in range(1, 13)))
SEEDS = (42,43,44)
MECHANISM = (('D1','D8'),('D1','D9'),('D4','D0c'),('D6','D1'),
             ('D3','D2'),('D5','D0c'),('D0c','D7'))
NET = tuple((a,b) for a in ('D0','D4','D6') for b in ('ACC','D12'))
LABELS = dict(zip(ARMS,('纯 ACC 主干','完整声学监督','中心化完整声学监督',
    '身份主效应','词主效应','身份与词的交互','去词主效应','窗口残差',
    '身份主效应与交互','去身份主效应','随机身份码','置换身份主效应',
    '同词异人声学监督','同人同词错窗声学监督','同容量纯 ACC 身份训练')))


def comparisons(lookup, pairs):
    rng = np.random.default_rng(261203)
    indices = rng.integers(0,10,(10000,10))
    signs = np.array(list(itertools.product((-1,1),repeat=10)))
    out = []
    for a,b in pairs:
        if a not in lookup or b not in lookup:
            continue
        d = lookup[b][:,1] - lookup[a][:,1]
        out.append(dict(candidate=a, comparator=b, benefit=float(d.mean()),
                        ci95=np.quantile(d[indices].mean(1), [.025,.975]).tolist(),
                        p=float(np.mean(abs((signs*d).mean(1))>=abs(d.mean())-1e-12)),
                        per_user=d.tolist()))
    prev = 0.
    for rank, row in enumerate(sorted(out,key=lambda row:row['p'])):
        prev = max(prev,(len(pairs)-rank)*row['p'])
        row['holm_p'] = min(1.,prev)
    return out


def run():
    bundles = [json.loads(f.read_text(encoding='utf-8')) for arm in ARMS for seed in SEEDS
               if (f := OUT/f'{arm}_seed{seed}_public.json').exists()]
    rows = [r for b in bundles for r in b['rows']]
    seeds = {arm: sorted(b['seed'] for b in bundles if b['arm']==arm) for arm in ARMS}
    complete = all(v == list(SEEDS) for v in seeds.values())
    shared = sorted(set.intersection(*(set(v) for v in seeds.values() if v))) if rows else []
    assert all(len(b['rows']) == 50 and len({(r['stage'],r['word'],r['user']) for r in b['rows']}) == 50 for b in bundles)
    report = ['# 声学信息分解与跨词 ACC 认证','',
              f'完整主实验：{"是" if complete else "运行中"}。当前比较使用共同已完成种子 {shared}。'
              '每人四词 K12 注册，查询单词，注册与查询均只用 ACC。十目标为主，'
              '另列 U05 仅退出目标宏平均的九目标结果。历史词池已用于探索。','']
    payload = {}
    for stage in ('dev','history'):
        lookup = {}
        for arm in ARMS:
            subset = [r for r in rows if r['stage']==stage and r['arm']==arm and r['seed'] in shared]
            if subset:
                lookup[arm] = np.array([[np.mean([r[m] for r in subset if r['user']==u])
                                        for m in METRICS] for u in range(1,11)])
        macro = {arm:dict(all10=z.mean(0).tolist(), nine=np.delete(z,4,axis=0).mean(0).tolist())
                 for arm,z in lookup.items()}
        payload[stage] = dict(macro=macro, mechanism=comparisons(lookup,MECHANISM),
                              net=comparisons(lookup,NET), centering=comparisons(lookup,[('D0c','D0')]))
        report.extend([f'## {stage}', '', '| 组 | EER % | HTER % | FAR % | FRR % | AUC |',
                       '|---|---:|---:|---:|---:|---:|'])
        for arm,values in macro.items():
            e,h,a,r,auc = values['all10']
            report.append(f'| {arm} {LABELS[arm]} | {100*e:.3f} | {100*h:.3f} | {100*a:.3f} | {100*r:.3f} | {auc:.5f} |')
        report.extend(['','HTER 差值用对照减候选，正值为收益。以用户为配对单位，按比较族进行 Holm 校正。','',
                       '| 比较 | 收益（百分点） | 95% 区间 | Holm p |','|---|---:|---:|---:|'])
        for row in payload[stage]['mechanism'] + payload[stage]['net']:
            lo, hi = row['ci95']
            report.append(f"| {row['candidate']} vs {row['comparator']} | {100*row['benefit']:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] | {row['holm_p']:.4f} |")
        report.append('')
    summary = dict(complete=complete, common_seeds=shared, completed_seeds=seeds,
                   metrics=METRICS, results=payload, per_user_seed_word=rows)
    stage_users, stage_seeds = {}, {}
    for stage in ('dev','history'):
        stage_users[stage] = {}
        stage_seeds[stage] = {}
        for arm in ARMS:
            selected = [r for r in rows if r['stage'] == stage and r['arm'] == arm and r['seed'] in shared]
            if selected:
                stage_users[stage][arm] = [[round(float(np.mean([r[m] for r in selected if r['user'] == u])),7)
                                          for m in METRICS] for u in range(1,11)]
                stage_seeds[stage][arm] = [[round(float(np.mean([r[m] for r in selected if r['seed'] == seed])),7)
                                          for m in METRICS] for seed in shared]
    (OUT/'summary_public.json').write_text(json.dumps(
        dict(complete=complete, common_seeds=shared, metrics=METRICS, results=payload,
             user_order=list(range(1,11)), per_user=stage_users, per_seed=stage_seeds), separators=(',',':')),encoding='utf-8')
    training = [record for bundle in bundles for record in bundle['training']]
    matched = {}
    for record in training:
        key = (record['seed'], record['fold'])
        hashes = (record['initial_sha256'], record['batch_sha256'])
        assert matched.setdefault(key, hashes) == hashes
        assert [entry['step'] for entry in record['trace']] == [100,200,300,400,500]
    (OUT/'training_audit_public.json').write_text(json.dumps(training),encoding='utf-8')
    (OUT/'verification_public.json').write_text(json.dumps(dict(
        complete=complete, matched_initialization_and_batches=True,
        recorded_new_models=len(training), evaluation_audio_reads=0,
        arm_seed_evaluations=len(bundles), per_evaluation_rows=50,
        new_session_status='No independent session supplied'),indent=2),encoding='utf-8')
    (OUT/'historical_results_public.json').write_text(json.dumps(summary,ensure_ascii=False),encoding='utf-8')
    (OUT/'report.md').write_text('\n'.join(report),encoding='utf-8')
    print(f'{len(bundles)}/{len(ARMS)*len(SEEDS)} arm-seed evaluations; common seeds {shared}')


if __name__ == '__main__':
    run()
