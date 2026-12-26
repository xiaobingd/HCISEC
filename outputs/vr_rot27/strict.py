from joint import *
import time,json
sys.path.insert(0,str(base.resolve()))
from train import Forward2D,GeneratorAudioToAcc
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression
def unit(x):return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
def previous(w):
    return (w-1-(w%5==0))%40
def proto(a):
    a=unit(a-a[fit].mean(0))
    ref=unit(np.stack([[a[fit&(u==i)&(w==(j if j%5!=4 else j-1))].mean(0) for j in range(40)] for i in range(1,11)]))
    return np.stack([np.einsum('nd,ind->in',a,ref[:,previous(w)]),(a@unit(np.stack([a[fit&(u==i)].mean(0) for i in range(1,11)])).T).T])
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
        z=torch.cat([g(b) for b in scale(X[ind]).split(32)])
        ref=torch.stack([z[w[ind]==(j if j%5!=4 else j-1)].mean(0) for j in range(40)])
        v=[]
        for j in range(0,len(w),32):
            a=X[j:j+32]
            audio=g(scale(a))
            cyc=(f(audio)+1)*.5*(hi-lo)+lo
            c=(cyc-a).abs().mean((1,2,3))
            v.append(torch.stack([torch.stack([(audio-(ref[previous(w[j:j+32])] if h==0 else z.mean(0))).abs().mean((1,2,3)),c],1) for h in (0,1)]).cpu().numpy())
        result.append(-np.concatenate(v,1))
        print('cycle',K,owner,flush=True)
    return np.stack(result,1)
s=(base/'robust.py').read_text()
s=s[s.index('y=u[None'):s.index("out={'same'")]
s=s.replace("x['ACC']]+[x[k] for k in extra]","x[sub[key]]]+([x['T8']] if key in ['B1','B3','W3'] else [])")
assert 'x[sub[key]]' in s
s=s.replace("cal=(r>=3)&(r<5)","cal=(r>=3)&(r<5)&(w%5!=4)").replace("q=r>=5","q=(r>=5)&(w%5==4)").replace('800 and q.sum()==1200','640 and q.sum()==240').replace('fa/108,fr/12,(fa+9*fr)/216','fa/21.6,fr/2.4,(fa+9*fr)/43.2')
for K in (2,):
    x,w,r,u,fit,Y=data(K)
    assert not np.any(fit&(r>=3))
    assert len(set(zip(u,w,r)))==3199
    folder=Path(f'k{K}')
    fn=folder/'scores.npy'
    if not fn.exists():np.save(fn,cycle(K))
    gen=np.load(fn)
    assert gen.shape==(2,10,3199,2)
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
    registration=fit.copy()
    results={}
    for h in (0,1):
        D={'ACC':features['id'][h],'B2':features['audio'][h],'W2':features['wrong'][h],'T8':gen[h]}
        D.update({k:D[a] for k,a in sub.items()})
        exec(s.replace('for k in arms}',"for k in arms}").replace('x={k:views(k,tr) for k in arms}',"x={k:views(k,tr) for k in D}"))
        assert not (registration&q).any() and not (registration&cal).any() and not set(w[q])&set(w[registration|cal])
        results[f'{h}_standard']=run(False)
        exec(s.replace('np.minimum(loc,limit)','np.minimum(loc,9.99)').replace('x={k:views(k,tr) for k in arms}',"x={k:views(k,tr) for k in D}"))
        results[f'{h}_balanced']=run(False)
    (folder/'metrics.json').write_text(json.dumps(results))
    print('done',K,flush=True)
