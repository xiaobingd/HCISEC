import itertools
import json
from pathlib import Path
import numpy as np

OUT=Path(r'D:\Codex\HCISEC\outputs\vr261209_innovation2_acoustic_readout')
rows=[row for path in OUT.glob('*_seed*_public.json')
      for row in json.loads(path.read_text(encoding='utf8'))['rows']]
comparisons=[('C','D'),('B','A'),('C','B'),('C','P0'),('C','A')]
users=range(1,11)
rng=np.random.default_rng(261209)
boots=rng.integers(0,10,(10000,10))
signs=np.array(list(itertools.product((-1,1),repeat=10)))
report=[]
for stage in ('dev','history'):
    for metric in ('EER','HTER','FAR','FRR'):
        family=[]
        for a,b in comparisons:
            def user_values(arm):
                return np.array([np.mean([r[metric] for r in rows
                     if r['user']==u and r['arm']==arm and r['stage']==stage]) for u in users])
            for arm in (a,b):
                assert {r['seed'] for r in rows if r['arm']==arm and r['stage']==stage}=={42,43,44}
            delta=user_values(b)-user_values(a)
            family.append(dict(stage=stage,metric=metric,candidate=a,control=b,
                benefit=float(delta.mean()),ci95=np.quantile(delta[boots].mean(1),[.025,.975]).tolist(),
                p=float(np.mean(np.abs((delta*signs).mean(1))>=abs(delta.mean())-1e-12))))
        adjusted=0.
        for j,row in enumerate(sorted(family,key=lambda x:x['p'])):
            adjusted=max(adjusted,min(1.,(len(family)-j)*row['p']))
            row['holm_p']=adjusted
        report.extend(family)
(OUT/'paired_statistics_public.json').write_text(json.dumps(report,indent=2),encoding='utf8')

