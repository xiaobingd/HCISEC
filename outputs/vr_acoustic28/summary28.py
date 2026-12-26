import json
from pathlib import Path
z={}
for fn in ['eval28.log','pool28.log']:
    for line in Path(fn).read_text().splitlines():
        tag,stage,arm,method,j,*rates=line.split()
        assert tag=='R' and len(rates)==5
        arr=z.setdefault(stage,{}).setdefault(arm,{}).setdefault(method,[])
        assert int(j)==len(arr)
        arr.append(list(map(float,rates)))
assert sum(len(t) for a in z.values() for b in a.values() for t in b.values())==1680
Path('summary28.json').write_text(json.dumps(z))
for stage,a in z.items():
    for arm,b in a.items():
        for method,t in b.items():
            assert len(t)==14
            print(stage,arm,method,*t[0])
