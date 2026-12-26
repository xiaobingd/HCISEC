import json,sys
from pathlib import Path
for name in ['metrics','balanced']:
    src=json.loads((Path(sys.argv[1])/(name+'.json')).read_text())
    for split,arms in src.items():
        for arm,d in arms.items():
            if arm=='B0':continue
            k=arm.replace('ACC','B0')
            print('Z',name[0],split,k,*d['counts'],round(d['rates'][3],5))
            for t in [0,1]:
                print('P',name[0],split,k,t,*[v[t] for v in d['users'].values()])
