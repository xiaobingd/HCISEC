import numpy as np,base64,zlib,json,itertools
from pathlib import Path
D=np.load('reference_embeddings_private.npz')
idx=D['indices']
W,U=[np.load(k+'.npy')[idx] for k in ['word','user']]
words=[0,10,7,13,15,4,6,2,5,14,1,11]
assert np.array_equal(idx,np.flatnonzero(np.isin(np.load('word.npy'),words)))
v=np.frombuffer(zlib.decompress(base64.b64decode(Path('film36.b64').read_bytes())),dtype='<f4').reshape(len(idx),6).astype(float)
m=np.isfinite(v).all(1)
assert m.sum()==606
X=np.load('acc.npy',mmap_mode='r')[idx].astype(float)
def cell(x):
 return np.array([x[(W==w)&(U==u)&m].mean(0) for w in words for u in range(1,11)]).reshape(12,10,-1)
V=cell(v)
G=cell(np.c_[X.mean(2),X.std(2)])
# Remove each band's temporal mean, summarize local contrast and change at two scales
b=X.reshape(-1,3,49,146)[:,:,:48].reshape(len(X),3,12,4,146).mean(3)
b-=b.mean(3,keepdims=True)
parts=[]
for n in (5,20):
 t=b[:,:,:,:140].reshape(len(X),3,12,-1,n).mean(-1)
 parts.extend([t.std(3),np.abs(np.diff(t,axis=3)).mean(3),np.quantile(t,.9,axis=3)])
L=cell(np.stack(parts,3))
R=np.random.default_rng(38)
perms=np.stack([np.arange(10)]+[R.permutation(10) for _ in range(499)])
A=V[:,perms].transpose(1,0,2,3)
loss=np.zeros((500,10,3,4,4))
cnt=np.zeros((10,3))
for f in range(3):
 e=cell(D['embeddings'][f]).astype(float)
 e/=np.linalg.norm(e,axis=2,keepdims=True)
 test=np.arange(4*f,4*f+4)
 sim=e[test]@e[test].transpose(0,2,1)
 order=np.argsort(-sim,axis=2).argsort(axis=2)
 for i,j in itertools.combinations(range(10),2):
    train=np.ones((12,10),bool)
    train[test]=False
    train[:,[i,j]]=False
    T=A[:,train]
    N=np.concatenate([np.ones((len(T),64,1)),T[:,:,3:]],2)
    beta=np.linalg.pinv(N)@T[:,:,:3]
    Y=T[:,:,:3]-N@beta
    scale=Y.std(1,keepdims=True).clip(1e-6)
    Y/=scale
    diff=A[:,test,i]-A[:,test,j]
    truth=(diff[:,:,:3]-diff[:,:,3:]@beta[:,1:])/scale
    def kernel(x):
        t=x[train]
        h=(x-t.mean(0))/t.std(0).clip(1e-6)/np.sqrt(t.shape[1])
        return h[train]@h[train].T,(h[test,i]-h[test,j])@h[train].T
    ke,kg,kl=map(kernel,[e,G,L])
    pred=[np.zeros_like(truth)]
    for blocks in ([ke],[ke,kg],[ke,kg,kl]):
        k,q=map(sum,zip(*blocks))
        pred.append(np.linalg.solve(k+np.eye(64),q.T).T@Y)
    def distance(y):return np.concatenate([y,np.linalg.norm(y,axis=2,keepdims=True)],2)
    # Separately regress magnitude directly on absolute feature differences
    ii,jj=np.triu_indices(8,1)
    def pairs(t):
        t=t.reshape(-1,8,8,t.shape[-1])
        return (t[:,:,ii]-t[:,:,jj]).reshape(len(t),224,-1)
    target=np.linalg.norm(pairs(Y),axis=2).T
    center=target.mean(0)
    def pair_kernel(x):
        tr=x[train]
        h=(x-tr.mean(0))/tr.std(0).clip(1e-6)
        t=np.abs(pairs(h[train])[0])
        q=np.abs(h[test,i]-h[test,j])
        q=q-t.mean(0)
        t=t-t.mean(0)
        return t@t.T/t.shape[1],q@t.T/t.shape[1]
    pk=list(map(pair_kernel,[e,G,L]))
    mag=[np.broadcast_to(center[:,None],(500,4))]
    for r in (1,2,3):
        k,q=map(sum,zip(*pk[:r]))
        mag.append((center+np.linalg.solve(k+np.eye(224),q.T).T@(target-center)).T)
    errors=np.stack([(distance(p)-distance(truth))**2 for p in pred],2)
    errors[:,:,:,3]=(np.stack(mag,2)-np.linalg.norm(truth,axis=2)[:,:,None])**2
    for a,b in [(i,j),(j,i)]:
        masks=np.stack([np.ones(4),order[:,a,b]<=2,order[:,a,b]==1])
        cnt[a]+=masks.sum(1)
        loss[:,a]+=np.einsum('kw,pwmc->pkwmc',masks,errors).sum(2)
 print(f,flush=True)
assert (cnt==[108,24,12]).all()
loss/=cnt[None,:,:,None,None]
l=loss.mean(1)
relative=100*(1-l[:,:,3]/l[:,:,2])
z=dict(counts=cnt[0].tolist(),mse=l[0].tolist(),gain=relative[0].tolist(),p=((relative>=relative[0]).mean(0)).tolist(),user_mse=loss[0,:,1].tolist())
Path('pair38b.json').write_text(json.dumps(z,allow_nan=False))
print(relative[0],z['p'])
