import numpy as np,sys
for mode in ('first','peak'):
 for ms in (620,1000,1500,2000,2500,3000):
    if mode=='peak' and ms==3000:continue
    for arm in ('A0','A1','A2','A4'):
        z=np.stack([np.load(f'duration33/{mode}{ms}_{arm}_{seed}.npy') for seed in (42,43,44)])*100
        for stage,a in enumerate(z.transpose(1,0,2,3)):
            for i,v in enumerate(np.vstack([a.mean((0,1)),a.mean(1),a.mean(0)])):
                print(mode,ms,arm,stage,i,*v.round(4))