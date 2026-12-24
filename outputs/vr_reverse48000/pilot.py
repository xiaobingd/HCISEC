import numpy as np,json,sys
from pathlib import Path
from sklearn.metrics import roc_auc_score
base=Path(sys.argv[1])
root=base/'work/vr_reverse48000'
def labels(i):
    with np.load(base/f'work/vr_t8_repeat48000/private{i}.npz') as d:
        return d['w'][(d['r']==3)&np.isin(d['w'],[0,20])]
w=np.concatenate([labels(i) for i in range(1,11)])
assert all(sorted(labels(i))==[0,20] for i in range(1,11))
u=np.repeat(np.arange(10),2)
out={}
for i in range(10):
    e=np.load(root/f'pilot{i+1}.npy')
    gap=np.delete(e,i,0).min(0)-e[i]
    own=u==i
    out[f'U{i+1:02d}']=[int((gap[own]>0).sum()),int((gap[~own]>0).sum()),float(gap[own].mean()),float(gap[~own].mean()),roc_auc_score(own,-e[i]),roc_auc_score(own,gap)]
print(json.dumps(out))
(base/'outputs/vr_reverse48000/pilot.json').write_text(json.dumps(out))
