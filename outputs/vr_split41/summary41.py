import numpy as np
from pathlib import Path
out=Path('split41')
m=np.stack([np.load(out/f'm_{seed}.npy') for seed in (42,43,44)])*100
assert m.shape==(3,4,2,10,5) and np.isfinite(m).all()
assert np.allclose(m[...,2],m[...,:2].mean(-1))
m=np.concatenate([m,np.stack([np.load(Path('split41b')/f'm_{s}.npy') for s in (42,43,44)])*100],axis=1)
for a in range(6):
 for k in range(2):
    b=m[:,a,k]
    for i,row in enumerate(np.vstack([b.mean((0,1)),b.mean(1),b.mean(0)])):
        print('RR',a,k,i,*np.round(row,5))
for arm in ['id','dual','audio','wrong','wordmean','wordcode']:
    out=Path('split41b' if arm.startswith('word') else 'split41')
    p=np.stack([np.load(out/f'p_{arm}_{s}_{f}.npy') for s in (42,43,44) for f in range(3)])
    print('PP',arm,*np.round(p.mean(0),5))