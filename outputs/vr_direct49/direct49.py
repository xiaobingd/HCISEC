import numpy as np,torch,json
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
torch.set_num_threads(1)
root=Path.cwd()
pool=root.parent/'vr_ae_ablate'
D=Path('/root/vr_fullband_resume_42522')
prep=Path('prepare.py').read_text()
exec(prep[prep.index('def embed'):prep.index('def center')])
exec(prep[prep.index('chunks=[]'):prep.index('    return np.stack([t[:,i]')]+'    return t\n')
cache=dict(np.load('private.npz'))
assert all(np.array_equal(cache[k],v) for k,v in zip('uwr',(u,w,r)))
allsc=[score(raw)]
del T,chunks
for i in ids:
    mask=fit&(u==i)
    convert=lambda v:torch.tensor(v,dtype=torch.float32)/127.5-1
    lo,hi=torch.quantile(convert(x[mask]).flatten(),torch.tensor([.01,.99]))
    def piece(v,k):
        t=(2*(convert(v)-lo)/(hi-lo)-1).clamp(-1,1)
        return embed(t.mean(1,keepdim=True) if k==0 else t).numpy()
    for k in range(2):
        h=np.concatenate([piece(v,k) for v in np.array_split(x,40)])
        allsc.append(score(unit(StandardScaler().fit(h[mask]).transform(h))))
    print(i,flush=True)
src=Path('ablate.py').read_text()
src=src[src.index('def cut'):src.index('truth=y[:,q]')]
src=src[:src.index('    groups=')]+"    groups={'ACC':[],'Errors':['Errors']}\n"+src[src.index('    for key,extra'):]
src=src.replace('reshape(10,-1)','reshape(len(y),-1)').replace('range(10)','range(len(y))')
src=src[:src.index('def views')]+"""def views(key,tr):
    return normalize(D[key],tr)
"""+src[src.index('def baseline'):]
np.save('direct49_private.npy',np.array(allsc))
result={}
for omit in range(11):
    cal=(r>=3)&(r<5)&(u!=omit)
    people=np.array([i for i in ids if i!=omit])
    y=u[None,:]==people[:,None]
    a=cache['ACC'][people-1].copy()
    for j,i in enumerate(people):
        others=people[people!=i]-1
        for k in range(3):
            v=allsc[0 if k==0 else 2*i-2+k]
            val=v[:,i-1]
            if not omit:assert np.allclose(val-v[:,others].max(1),a[j,:,k],atol=1e-5)
            a[j,:,k]=val
    D={'ACC':a,'Errors':cache['T8'][people-1,:,2:4]}
    exec(src)
    for key in ['B0','ACC','Errors']:
        for j,i in enumerate(people):
            z=pred[key][j]-rules[key]['locked' if key=='B0' else 'capped'][j]
            b=y[j,q]
            for mode in (['keep','drop'] if omit else ['all']):
                keep=b|((u[q]==omit) if mode=='drop' else (u[q]!=omit))
                result.setdefault((key,mode,int(i)),[]).append((z[keep],b[keep]))
summary={}
for (k,m,i),rows in result.items():
    z,b=map(np.concatenate,zip(*rows))
    fa=(z[~b]>0).mean()
    fr=(z[b]<=0).mean()
    f,t,_=roc_curve(b,z,drop_intermediate=False)
    summary.setdefault(k+'_'+m,[]).append(np.array([fa,fr,(fa+fr)/2,np.interp(0,f+t-1,f)])*100)
for k,v in summary.items():
    print(k,np.mean(v,0),flush=True)
    summary[k]=np.round(v,5).tolist()
Path('direct49.json').write_text(json.dumps(summary,separators=(',',':')))
