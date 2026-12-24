import json
from pathlib import Path
from statistics import mean
d=json.loads(Path('unseen_v1.json').read_text())
assert len(d)==5
def summary(rows):
    fa,fr,n,m=[sum(r[i] for r in rows) for i in range(1,5)]
    a=100*fa/n
    b=100*fr/m
    return [fa,fr,round(a,4),round(b,4),round((a+b)/2,4),round(mean(r[5] for r in rows),4),round(mean(r[6] for r in rows),5),round(100*sum(r[7] for r in rows)/(840*len(rows)),4)]
output={}
for name in d[0]['arms']:
    profiles=[row for fold in d for row in fold['arms'][name]]
    assert len(profiles)==40
    output[name]=dict(total=summary(profiles),users=[summary([row for row in profiles if row[0]==i]) for i in range(1,11)],folds=[summary(f['arms'][name]) for f in d])
for i,(key,val) in enumerate(output.items()):
    for j,row in enumerate([val['total']]+val['users']+val['folds']):
        print('ZZ',i,j,*row)
