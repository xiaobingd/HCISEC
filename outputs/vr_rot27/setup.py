from pathlib import Path
import numpy as np,sys
base=Path('../vr_t8_repeat48000')
for K in (2,):
    folder=Path(f'k{K}')
    inputs=folder/'inputs48000'
    inputs.mkdir(parents=True,exist_ok=True)
    for owner in range(1,11):
        name=f'private{owner}.npz'
        d=np.load(base/'inputs48000'/name)
        a=np.load(name)
        ix=a[f'i{K}']
        w,r=d['w'],d['r']
        assert len(ix)==K*32 and np.all(r[ix]<3) and np.array_equal(ix,np.sort(np.concatenate([p[np.argsort(r[p])][:K] for j in range(40) if j%5!=4 for p in [np.flatnonzero((w==j)&(r<3))]])))
        np.savez(inputs/name,x=d['x'][ix],y=a[f'y{K}'],ix=np.arange(len(ix)),w=w[ix]-w[ix]//5,r=r[ix])
    s=(base/'train.py').read_text().split("if __name__")[0]
    s=s.replace('range(40)','range(32)').replace('choice(40,4','choice(32,4').replace('step%25==0','step%500==0')
    (folder/'train.py').write_text(s+"\nif __name__=='__main__':train(42,False)\n")
