import json
import statistics
import sys
from pathlib import Path

output = Path(sys.argv[1])
data = json.loads((output/'metrics.json').read_text())
assert set(data)=={f'U{i:02}' for i in range(1,11)}
names={'acc192':'纯 ACC192','generated_audio':'＋生成 Audio','cycle_acc':'＋循环 ACC','dual':'＋两者'}
metrics=('eer','far','frr','hter','auc')
for methods in data.values():
    for row in methods.values():
        assert row['genuine'] == 120 and row['impostor'] == 1080
        assert abs(row['fa']/row['impostor']-row['far']) < 1e-12
        assert abs(row['fr']/row['genuine']-row['frr']) < 1e-12
        assert abs((row['far']+row['frr'])/2-row['hter']) < 1e-12
summary={}
for key in names:
    rows=[methods[key] for methods in data.values()]
    totals={m:sum(row[m] for row in rows) for m in ('fa','fr','genuine','impostor')}
    summary[key]={'macro':{m:statistics.mean(row[m] for row in rows) for m in metrics},'counts':totals}
    far=totals['fa']/totals['impostor']
    frr=totals['fr']/totals['genuine']
    summary[key]['pooled']={'far':far,'frr':frr,'hter':(far+frr)/2}
(output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

lines=[
    '# 十人个人时序 CycleGAN 严格同词认证',
    '',
    '复用 U01、U02 各 600 步权重，其余八人各用自己的注册 Audio–ACC 配对、以相同结构与目标独立训练 600 步，种子 42。沿用先前时序模型的训练集归一化范围。新增用户的 Audio 时间补偿从本人注册重复中估计。U01、U02、U06、U09 各有 119 条有效训练配对，其余六人各 120 条。U05、U09 的注册延迟达到搜索上界，沿用该配置记录结果。校准和查询阶段用既有 IMU 时间区间，并只提取原始 ACC。',
    '',
    '十个目标、40 词、每词前 3 遍注册、接着 2 遍校准、最后 3 遍查询。认证使用前一轮白化原型和预设融合权重，单分支 75/25，双分支 75/12.5/12.5。每个目标的阈值采用自身校准冒充分数的第 95 分位。EER 从查询分数计算，FAR、FRR、HTER 用锁定阈值。',
    '',
    '## 十人宏平均',
    '',
    '| 方法 | EER | FAR | FRR | HTER | AUC |',
    '|---|---:|---:|---:|---:|---:|',
]
def fmt(row):
    return ' | '.join([*(f'{row[m]:.2%}' for m in metrics[:-1]),f'{row["auc"]:.5f}'])
for key,label in names.items():
    lines.append(f'| {label} | {fmt(summary[key]["macro"])} |')
lines.extend(['','## 逐用户结果','','| 用户 | 方法 | EER | FAR | FRR | HTER | AUC | 误接受/冒充 | 误拒/本人 |','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
for owner,methods in sorted(data.items()):
    for key,label in names.items():
        v=methods[key]
        lines.append(f'| {owner} | {label} | {fmt(v)} | {v["fa"]}/{v["impostor"]} | {v["fr"]}/{v["genuine"]} |')
lines.extend(['','同一条查询在不同目标上可形成多个冒充试次。汇总 JSON 同时给出宏平均和按试次合并的 FAR、FRR、HTER。由于沿用历史查询词，本轮属于既有协议复核。'])
(output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

