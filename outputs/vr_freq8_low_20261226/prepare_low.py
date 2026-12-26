from pathlib import Path
import numpy as np, sys
K=int(sys.argv[1])
assert K in (1,2)
out=Path('matched_low_k'+str(K))
out.mkdir(exist_ok=True)
for i in range(1,11):
    d=np.load(f'private{i}.npz')
    r,w,ix=d['r'].copy(),d['w'],d['ix']
    keep=np.concatenate([p[np.argsort(r[ix[p]])][:K] for k in range(40) for p in [np.flatnonzero(w[ix]==k)]])
    keep.sort()
    assert len(keep)==40*K and np.all(r[ix[keep]]<3)
    # Keep only legal training pairs on disk. Evaluation reads original ACC separately.
    np.savez(out/f'private{i}.npz',x=d['x'][ix[keep]],y=d['y'][keep],ix=np.arange(len(keep)),r=r[ix[keep]],w=w[ix[keep]])
s=Path('train.py').read_text()
s=s.replace('device=\'cuda\' if torch.cuda.is_available() else \'cpu\'',"device='cpu'")
s=s.replace('from train_detail_full import DiscriminatorAudio,DiscriminatorAcc,compute_gradient_penalty,detail',"""from train_detail_full import DiscriminatorAudio,DiscriminatorAcc,compute_gradient_penalty,detail
import inspect, torch.autograd as autograd
exec(inspect.getsource(compute_gradient_penalty).replace('gradients.view','gradients.reshape'))""")
s=s.replace('begin=time.time()',"""g.to(memory_format=torch.channels_last)
        f.to(memory_format=torch.channels_last)
        da.to(memory_format=torch.channels_last)
        dx.to(memory_format=torch.channels_last)
        begin=time.time()""")
s=s.replace('rng.choice(40,4,False)','rng.choice(40,2,False)')
if K==1:
    s=s.replace('>=2','>=1').replace('r[ix][perm]!=','r[ix][perm]==').replace('groups[k],2,False','groups[k],2,True')
    s=s.replace('alt=g(X[j])','alt=g((X[j]+.015*torch.randn_like(X[j])).clamp(-1,1))')
    s=s.replace('X[h].mean(-1).std(0)','X[h].mean(-1).std(0,unbiased=False)')
(out/'train.py').write_text(s)
