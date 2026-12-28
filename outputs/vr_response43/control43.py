import numpy as np,itertools,json
from pathlib import Path
folds=[[0,10,7,13],[15,4,6,2],[5,14,1,11]]
words=np.ravel(folds)
ds=[np.load('t_42_%d.npz'%i) for i in range(3)]
ix=ds[0]['indices']
u,w,o=[np.load(k+'.npy')[ix] for k in ['user','word','ordinal']]
assert np.array_equal(ix,np.flatnonzero(np.isin(np.load('word.npy'),words)))
Y=np.full((len(ix),39),np.nan)
for f,d in enumerate(ds):
 j=d['mask']
 assert np.array_equal(ix,d['indices']) and not np.isin(w[j],folds[f]).any()
 y=d['target']*d['std']+d['mean']
 both=j&np.isfinite(Y).all(1)
 assert np.allclose(Y[both],y[both],atol=1e-5)
 Y[j]=y[j]
import base64,zlib
V=np.frombuffer(zlib.decompress(base64.b64decode(Path('film36.b64').read_bytes())),dtype='<f4').reshape(len(ix),6).astype(float)
valid=np.isfinite(Y).all(1)&np.isfinite(V).all(1)
X=np.load('acc.npy',mmap_mode='r')[ix].astype(float)
X=np.c_[X.mean(2),X.std(2)]
assert np.load('valid.npy')[ix].all()
cells=[]
for i in range(1,11):
 for k in words:
    j=np.flatnonzero(valid&(u==i)&(w==k))
    assert len(j)>=2 and len(set(o[j]))==len(j)
    cells.append(j[np.argsort(o[j])])
print(valid.sum(),min(map(len,cells)),max(map(len,cells)))
def center(z):return z-z.mean(-2,keepdims=True)-z.mean(-3,keepdims=True)+z.mean((-2,-3),keepdims=True)
def cos(z):return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
rng=np.random.default_rng(43)
perms=np.stack([rng.permutation(10) for _ in range(4999)])
def test(z):
 z=center((z-z.mean((0,1,2)))/z.std((0,1,2)).clip(1e-6))
 i,j=np.triu_indices(12,1)
 a,b=cos(z[:,:,i]-z[:,:,j])
 S=np.einsum('ikd,jkd->kij',a,b)
 S=np.concatenate([S,S.transpose(0,2,1)])
 M=S.mean(0)
 ids=np.arange(10)
 own=np.diag(M)
 other=(M.sum(1)-own)/9
 top=(S.argmax(2)==ids).mean(0)
 null=M[ids,perms].mean(1)
 return np.c_[own,other,top].round(6).tolist(),float((1+(null>=own.mean()).sum())/5000)
def predict(x,y):
 out=[]
 for f in range(3):
    v=np.arange(4*f,4*f+4)
    t=np.delete(np.arange(12),v)
    for i,j in itertools.combinations(range(10),2):
        r=np.delete(np.arange(10),[i,j])
        def feat(z):
            a=z[:,r][:,:,t]
            scale=a.std((0,1,2)).clip(1e-6)
            train=center(a.mean(0)/scale).reshape(64,-1)
            h=(z[:,i,v]-z[:,j,v])/scale
            return train,h-h.mean(1,keepdims=True)
        A,H=feat(x)
        B,T=feat(y)
        D,R=feat(nuisance)
        ab=np.linalg.lstsq(D,B,rcond=None)[0]
        aa=np.linalg.lstsq(D,A,rcond=None)[0]
        B-=D@ab
        T-=R@ab
        A-=D@aa
        H-=R@aa
        K=A@A.T
        P=H@A.T@np.linalg.solve(K+np.eye(64)*np.trace(K)/64,B)
        for k,Q in enumerate((T,T[::-1])):
            out.append([i,j,f,k,np.sum(Q**2),np.sum((Q-P)**2),np.sum(P*Q),np.sum(P**2)])
 a=np.array(out)
 def stat(m):
    b,c,d,e=a[m,4:].sum(0)
    return [round(100*(1-c/b),4),round(d/np.sqrt(b*e),5)]
 return [dict(total=stat(a[:,3]==k),folds=[stat((a[:,3]==k)&(a[:,2]==f)) for f in range(3)],users=[stat((a[:,3]==k)&((a[:,0]==i)|(a[:,1]==i))) for i in range(10)]) for k in (0,1)]
result={}
for split in ('alternate','earlylate'):
 def agg(z):
    return np.array([[z[j[h::2] if split=='alternate' else np.array_split(j,2)[h]].mean(0) for j in cells] for h in range(2)]).reshape(2,10,12,-1)
 x,y=agg(X),agg(Y)
 nuisance=agg(V[:,3:])
 def adjust(z):
    n=center(nuisance).reshape(-1,3)
    return z-(n@np.linalg.lstsq(n,center(z).reshape(len(n),-1),rcond=None)[0]).reshape(z.shape)
 for name,data in [('acc',x),('full',y),('period',y[:,:,:,:7]),('spectrum',y[:,:,:,7:])]:
    users,p=test(adjust(data))
    pred=predict(x,data) if name!='acc' else []
    result[split+name]=dict(stability=users,p=p,pred=pred)
    print(split,name,np.mean(users,0).round(4),p,[v['total'] for v in pred],flush=True)
Path('control43.json').write_text(json.dumps(result,separators=(',',':')))
