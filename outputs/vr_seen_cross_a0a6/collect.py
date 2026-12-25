from pathlib import Path
import json,numpy as np
keys=['FAR','FRR','HTER','EER','AUC']
for a in range(7):
    files=sorted(Path('.').glob(f'A{a}_??.json'))
    if len(files)!=3: continue
    for stage in ['history','dev']:
        data=np.array([[[[r[k] for k in keys] for r in json.loads(f.read_text()) if r['user']==u and r['stage']==stage] for u in range(1,11)] for f in files])
        assert data.shape==(3,10,1 if stage=='history' else 4,5)
        for j,row in enumerate(np.concatenate([data.mean((0,1,2))[None],data.mean((1,2)),data.mean((0,2))])):
            print('RES',a,stage[0],j,*np.round(row*100,5))
