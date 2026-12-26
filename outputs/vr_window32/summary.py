import numpy as np
for mode in ('full','center','peak'):
 z=np.stack([np.load(f'win32_{mode}_{s}.npy') for s in (42,43,44)])
 for j,a in enumerate(z.transpose(1,0,2,3)):
    for i,row in enumerate(np.vstack([a.mean((0,1)),a.mean(1),a.mean(0)])):
        print('R',mode,j,i,*row.round(4))