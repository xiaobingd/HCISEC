import itertools,json
from pathlib import Path
import numpy as np
OUT=Path(r'D:\Codex\HCISEC\outputs\vr261209_acoustic_identity_selective_cycle')
rows=[json.loads(p.read_text()) for p in sorted(OUT.glob('owner*_adaptation_public.json'))]
assert sorted(r['user'] for r in rows)==list(range(1,11))
groups={}
for name in ('P0_ACC192','P1','P2','P3','P4'):
    views=('ACC192',) if name=='P0_ACC192' else ('fake_audio','fused_ACC192')
    for v in views:
        for q in ('0.95','0.99'):
            vals=[(r['rows'][name] if v=='ACC192' else r['rows'][name][v])[q] for r in rows]
            groups[name,v,q]=vals
metrics=('far','frr','eer','hter','auc')
macro=[dict(arm=k[0],view=k[1],threshold=k[2],metrics={m:float(np.mean([r[m] for r in v])) for m in metrics})
       for k,v in groups.items()]
rng=np.random.default_rng(42)
draw=rng.integers(0,10,(10000,10))
signs=np.array(list(itertools.product((-1,1),repeat=10)))
paired=[]
for m in ('eer','hter','far','frr'):
    family=[]
    for a,b in [('P3','P2'),('P4','P3'),('P4','P0_ACC192')]:
        def array(arm):
            view='ACC192' if arm=='P0_ACC192' else 'fused_ACC192'
            return np.array([r[m] for r in groups[arm,view,'0.95']])
        delta=array(b)-array(a)
        family.append(dict(candidate=a,control=b,metric=m,benefit=float(delta.mean()),
            ci95=np.quantile(delta[draw].mean(1),[.025,.975]).tolist(),
            p=float(np.mean(np.abs((signs*delta).mean(1))>=abs(delta.mean())-1e-12))))
    correction=0.
    for j,p in enumerate(sorted(family,key=lambda p:p['p'])):
        correction=max(correction,min(1.,(len(family)-j)*p['p']))
        p['holm_p']=correction
    paired.extend(family)

(OUT/'adaptation_results_public.json').write_text(json.dumps(dict(per_user=rows,macro=macro,paired=paired),indent=2),encoding='utf8')
md=['# AIS-CycleGAN 十人适配结果','',
    '第1–3遍训练和注册，第4–5遍校准，第6–8遍查询。每人40词，seed42。查询只用ACC。',
    '原判别器权重缺失，P2/P3/P4 使用同一配对与循环 L1 基础损失，各100步，只更新正向解码器。融合基线为ACC192白化同词原型，未复现ACC192+频率CNN强基线。历史查询为探索性。','',
    '|组|评分|校准分位|FAR|FRR|EER|HTER|AUC|','|---|---|---:|---:|---:|---:|---:|---:|']
for r in macro:
    v=r['metrics']
    md.append('|'+ '|'.join([r['arm'],r['view'],r['threshold'],*(f'{v[m]:.3%}' for m in metrics[:-1]),f'{v["auc"]:.4f}'])+'|')
(OUT/'report.md').write_text('\n'.join(md)+'\n',encoding='utf8')
print('\n'.join(md),flush=True)

