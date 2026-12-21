import json
from pathlib import Path
d=json.loads((Path(__file__).resolve().parents[1]/'vr_boundary47'/'summary.json').read_text(encoding='utf-8-sig'))
del d['U08']
assert len(d)==9
for k in d['U01']:
    if k.endswith('_bal') and ('ACC' not in k or k.startswith('N4')):
        x,y,z=[sum(row[k][i] for row in d.values()) for i in range(3)]
        print(k,x,y,*(f'{v:.2f}' for v in (100*x/9720,100*y/1080,50*(x/9720+y/1080),100*z/9)))
