from pathlib import Path
import numpy as np,sys
base=Path('../vr_t8_repeat48000')
for K in (2,1):
    folder=Path(f'k{K}')
    inputs=folder/'inputs48000'
    inputs.mkdir(parents=True,exist_ok=True)
    for owner in range(1,11):
        name=f'private{owner}.npz'
        d=np.load(base/'inputs48000'/name)
        a=np.load(name)
        ix=a[f'i{K}']
        w,r=d['w'],d['r']
        assert len(ix)==K*40 and np.all(r[ix]<3) and np.array_equal(ix,np.sort(np.concatenate([p[np.argsort(r[p])][:K] for j in range(40) for p in [np.flatnonzero((w==j)&(r<3))]])))
        np.savez(inputs/name,x=d['x'][ix],y=a[f'y{K}'],ix=np.arange(len(ix)),w=w[ix],r=r[ix])
    s=(base/'train.py').read_text().split("if __name__")[0]
    s=s.replace('step%25==0','step%500==0')
    if K==1:
        s=s.replace('min(map(len,groups))>=2','min(map(len,groups))==1').replace('r[ix][perm]!=','r[ix][perm]==').replace('groups[k],2,False','groups[k],2,True').replace('X[h].mean(-1).std(0)','X[h].mean(-1).std(0,unbiased=False)').replace('alt=forward(g,X[j])','alt=forward(g,(X[j]+.015*torch.randn_like(X[j])).clamp(-1,1))')
    (folder/'train.py').write_text(s+"\nif __name__=='__main__':train(42,False)\n")
