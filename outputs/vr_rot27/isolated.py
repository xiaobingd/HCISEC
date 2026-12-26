from joint import *
import time,json
sys.path.insert(0,str(base.resolve()))
from train import Forward2D,GeneratorAudioToAcc
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression
def unit(x):return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
def proto(a):
    a=unit(a-a[fit].mean(0))
    ref=unit(np.stack([[a[fit&(u==i)&(w==j)].mean(0) for j in range(40)] for i in range(1,11)]))
    return np.stack([np.einsum('nd,ind->in',a,ref[:,(w+h)%40]) for h in [0,1]])
@torch.inference_mode()
def cycle(K):
    folder=Path(f'k{K}')
    g=Forward2D().cuda().eval()
    f=GeneratorAudioToAcc(1,64,3,upsample='resize').cuda().eval()
    X=torch.tensor(x,device='cuda',dtype=torch.float32)/127.5-1
    result=[]
    for owner in range(1,11):
        p=folder/f'paired42_{owner}.pt' if K<3 else base.parent/'vr_generated_template'/f'T8_{owner}.pt'
        while not p.exists():time.sleep(10)
        state=torch.load(p,map_location='cpu',weights_only=True)
        g.load_state_dict(state['g'])
        f.load_state_dict(state['f'])
        lo,hi=state['bounds'].tolist()
        ind=np.flatnonzero(fit&(u==owner))
        lim=torch.quantile(X[ind].flatten(),torch.tensor([.01,.99],device='cuda'))
        assert np.allclose([lo,hi],lim.cpu().numpy(),atol=1e-5)
        def scale(a):return (2*(a-lo)/(hi-lo)-1).clamp(-1,1)
        z=torch.cat([g(b) for b in scale(X[fit]).split(32)])
        refs=torch.stack([torch.stack([z[(w[fit]==j)&(u[fit]==i)].mean(0) for j in range(40)]) for i in range(1,11)])
        v=[]
        for j in range(0,len(w),32):
            a=X[j:j+32]
            audio=g(scale(a))
            cyc=(f(audio)+1)*.5*(hi-lo)+lo
            c=(cyc-a).abs().mean((1,2,3))
            err=(audio[None]-refs[:,w[j:j+32]]).abs().mean((2,3,4))
            v.append(torch.stack([err,c.expand_as(err)],2).cpu().numpy())
        result.append(-np.concatenate(v,1))
        print(K,owner,flush=True)
    return np.stack(result)
s=(base/'robust.py').read_text()
s=s[s.index('y=u[None'):s.index("out={'same'")]
s=s.replace("x['ACC']]+[x[k] for k in extra]","x[sub[key]]]+([x['T8']] if key in ['B1','B3','W3'] else [])")
assert 'x[sub[key]]' in s
for K in (3,2,1):
    x,w,r,u,fit,Y=data(K)
    assert not np.any(fit&(r>=3))
    assert len(set(zip(u,w,r)))==3199
    folder=Path(f'k{K}')
    fn=folder/'matrix.npy'
    if not fn.exists():np.save(fn,cycle(K))
    gen=np.load(fn)
    assert gen.shape==(10,10,3199,2)
    raw=x.astype(float)
    d1=proto(raw.mean(3).reshape(len(w),-1))
    d2=proto(raw.std(3).reshape(len(w),-1))
    features={}
    for key in ('id','audio','wrong'):
        tmp=[]
        for seed in (42,43,44):
            f=folder/f'{key}{seed}.npy'
            while not f.exists():time.sleep(5)
            tmp.append(proto(np.load(f)))
        features[key]=np.stack([np.mean(tmp,0),d1,d2],-1)
    sub={'ACC':'ACC','B1':'ACC','B2':'B2','B3':'B2','W2':'W2','W3':'W2'}
    arms=list(sub)
    results={}
    for name in ('audio','cycle'):
        D={'ACC':features['id'][0],'B2':features['audio'][0],'W2':features['wrong'][0],'T8':gen[np.arange(10),np.arange(10),:,0 if name=='audio' else 1,None]}
        assert D['T8'].shape==(10,3199,1)
        D.update({k:D[a] for k,a in sub.items()})
        exec(s.replace('x={k:views(k,tr) for k in arms}',"x={k:views(k,tr) for k in D}"))
        results[name]=run(True)
        for arm in ('B1','B3'):
            b=results[name][arm]
            print('M',K,name,arm,*b['counts'],round(b['rates'][3],5))
            for j in (0,1):
                print('P',K,name,arm,j,*[a[j] for a in b['users'].values()])
    (folder/'isolated.json').write_text(json.dumps(results))
