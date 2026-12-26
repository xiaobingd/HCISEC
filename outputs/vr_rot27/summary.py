import json,numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from joint import data
for K in (1,2,3):
    root=Path(f'k{K}')
    x,w,r,u,fit,Y=data(K)
    q=r>=5
    scores=np.load(root/'matrix.npy')
    res=json.loads((root/'rotations.json').read_text())
    for arm in ['B1','B3']:
        for sh,v in enumerate(res):
            a=v[arm]
            print('R',K,arm,sh,*a['counts'],round(a['rates'][3],5))
            for j in range(2):
                print('C',K,arm,sh,j,*[b[j] for b in a['users'].values()])
    for j in range(2):
        for i in range(10):
            label=u[q]==i+1
            print('A',K,j,i,*[round(100*roc_auc_score(label,v[i,q,j]),3) for v in scores])
