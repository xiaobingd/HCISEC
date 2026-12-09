import json
from pathlib import Path
from statistics import mean

OUT=Path(r'D:\Codex\HCISEC\outputs\vr261209_innovation2_acoustic_readout')
rows=[row for path in sorted(OUT.glob('*_seed*_public.json'))
      for row in json.loads(path.read_text(encoding='utf-8'))['rows']]
metrics=('FAR','FRR','EER','HTER','AUC')
lines=['# 声学分支读出与跨词认证','',
       'K8 四词注册、单词查询。注册和查询均使用 ACC。开发查询共 197 窗，历史查询共 647 窗。历史词已用于探索。','',
       '|范围|词池|方法|种子数|FAR|FRR|EER|HTER|AUC|','|---|---|---|---:|---:|---:|---:|---:|---:|']
summary=[]
for excluded in ((),(5,8)):
    for stage in ('dev','history'):
        for arm in ('P0','A','B','B128','B39','C','D'):
            group=[r for r in rows if r['stage']==stage and r['arm']==arm and r['user'] not in excluded]
            if not group:
                continue
            seeds=sorted({r['seed'] for r in group})
            users=sorted({r['user'] for r in group})
            per_user={u:{m:mean(r[m] for r in group if r['user']==u) for m in metrics} for u in users}
            macro={m:mean(r[m] for r in per_user.values()) for m in metrics}
            summary.append(dict(excluded_targets=excluded,stage=stage,arm=arm,seeds=seeds,macro=macro,per_user=per_user))
            cells='|'.join(f'{macro[m]:.4f}' if m=='AUC' else f'{macro[m]:.3%}' for m in metrics)
            lines.append(f'|{len(users)} 目标|{stage}|{arm}|{len(seeds)}|{cells}|')
(OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(OUT/'per_user_results_public.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('\n'.join(lines))

