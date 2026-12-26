import numpy as np
from pathlib import Path
out=Path('pair37')
m=np.stack([np.load(out/f'm_{seed}.npy') for seed in (42,43,44)])*100
assert m.shape==(3,5,2,10,5) and np.isfinite(m).all()
assert np.allclose(m[...,2],m[...,:2].mean(-1))
for a in range(5):
 for k in range(2):
    b=m[:,a,k]
    for i,row in enumerate(np.vstack([b.mean((0,1)),b.mean(1),b.mean(0)])):
        print('RR',a,k,i,*np.round(row,5))