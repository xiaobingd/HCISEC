from extract import *
def stats(s,who,calmask,testmask,bal=False):
    neg=s[calmask&~who];pos=s[calmask&who]
    def criterion(t):
        a=(neg>t).mean();b=(pos<=t).mean()
        return max(a,b),a+b,a
    cut=min(np.unique(np.r_[-np.inf,neg,pos]),key=criterion) if bal else np.quantile(neg,.95,method='higher')
    fp,tp,_=roc_curve(who[testmask],s[testmask],drop_intermediate=False)
    return [int((s[testmask&~who]>cut).sum()),int((s[testmask&who]<=cut).sum()),round(float(np.interp(0,fp+tp-1,fp)),6)]
def zscore(v,m):
    return (v-v[m].mean(0))/np.maximum(v[m].std(0),1e-8)
def dual(z):
    return .75*z[:,0]+.125*(z[:,1]+z[:,2])

from sklearn.linear_model import LogisticRegression
cal=(r>=3)&(r<5)
results={}

assert len(set(zip(u,w,r)))==3199 and fit.sum()==1199 and cal.sum()==800 and q.sum()==1200
gen=out.parent/'vr_generated_template'/'relative23_private'
def loadmat(root,key,field):
    rows=[]
    for j in ids:
        with np.load(root/f'{key}_{j}.npz') as cache:
            rows.append(cache[field])
            bg=cal&(u!=j)
            assert np.allclose(cache['z'][:,0],zscore(acc[j-1],bg),atol=1e-4)
    return np.stack(rows)
def compete(mat):
    return np.stack([np.delete(mat,i,axis=0).min(0)-v for i,v in enumerate(mat)])
def normalize(mat):
    return np.stack([zscore(v,cal&(u!=i+1)) for i,v in enumerate(mat)])
extras={'B1':np.stack([np.load(out/f's2_{i}.npy') for i in ids]),
        'B2':loadmat(gen,'T7','z')[:,:,2],
        'B3':compete(normalize(loadmat(gen,'T8','audio')))}
for seed in (42,43,44):
    path,key=(gen,'AE') if seed==42 else (pool/'relative23_private',f'AE{seed}')
    extras[f'B4_{seed}']=compete(loadmat(path,key,'err'))
prior=json.loads((pool/'relative23.json').read_text())
for owner in ids:
    who=u==owner
    bg=cal&~who
    assert (q&who).sum()==120 and (q&~who).sum()==1080
    bounds=torch.quantile(T[fit&who].flatten(),torch.tensor([.01,.99],device=device))
    raw_acc=(2*(T-bounds[0])/(bounds[1]-bounds[0])-1).clamp(-1,1)
    def plain(vec):
        h=embed(vec).cpu().numpy()
        return score(unit(StandardScaler().fit(h[fit&who]).transform(h)))[owner-1]
    v=zscore(np.c_[acc[owner-1],plain(raw_acc.mean(1,keepdim=True)),plain(raw_acc)],bg)
    base=dual(v)
    label=f'U{owner:02d}'
    row={'B0':stats(base,who,cal,q,True)}
    assert row['B0'][:2]==prior[label]['Identity'][:2],(label,row,prior[label]['Identity'])
    for k,m in extras.items():
        x=m[owner-1]
        row[k]=stats(zscore(base,bg)+.1*zscore(x,bg),who,cal,q,True)
    results[label]=row
    print(label,flush=True)
(out/'summary.json').write_text(json.dumps(results))
