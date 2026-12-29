from pathlib import Path
src=Path('core.py').read_text().split('def run(')[0]
src=src.replace("arm=='A5'","arm=='B3'").replace("arm=='A1'","arm=='B4'").replace('pred=m(x[j],valid[j])[ok]', '''last=m.head[2]
            m.head[2]=nn.Identity()
            z=m(x[j],valid[j])
            m.head[2]=last
            pred=last(z)[ok]''').replace('        loss.backward()', '''        uid=torch.tensor(u[j])
        wid=torch.tensor(w[j])
        pos=(uid[:,None]==uid)&(wid[:,None]!=wid)
        assert pos.any(1).all()
        emb=F.normalize(z,dim=1)
        proto=F.normalize(pos.float()@emb,dim=1)
        sim=(emb*proto).sum(1)
        hard=F.relu(.8-sim.topk(10,largest=False).values).square().mean()
        if step in (1,100,500):print('audit',arm,step,float(loss),float(hard),flush=True)
        loss=loss+.25*hard
        loss.backward()''')
assert 'loss=loss+.25*hard' in src
src=src.replace("ck=Path(f'{arm}_","ck=Path(f'h54_{arm}_")
exec(src)
torch.set_num_threads(1)
exec(Path('paired47.py').read_text().split('data=np.load')[0].replace('from core import *',''))
assert 'topk' in build.__code__.co_names and 'identity_loss' in build.__code__.co_names
dest=Path('hard54');dest.mkdir(exist_ok=True)
for seed in (42,43,44):
 for fold in range(3):
  for arm in ('B3','B4'):
   path=dest/f'{arm}_{seed}_{fold}.npy'
   if path.exists():continue
   held=np.isin(w,folds[fold])
   n=np.load(f'normalization_fold{fold}_private.npz')
   mean,std=n['mean'][None,:,None],n['std'][None,:,None]
   d=np.load(f't_{seed}_{fold}.npz')
   assert np.array_equal(n['fit_indices'],idx[~held]) and np.array_equal(d['indices'],idx)
   assert not held[d['batches']].any() and not held[d['mask']].any() and d['batches'].shape==(500,40)
   m=build(seed,fold,arm,d,torch.tensor((raw[idx]-mean)/std),torch.tensor(V[idx]))
   m.head[2]=nn.Identity()
   h,l=[unit(encode(m.eval(),j,mean,std)) for j in (idx[held],ev)]
   a=ref['embeddings'][fold][held].astype(float)
   b=np.load(f'ref{fold}.npy').astype(float)
   _,z,_,anchor=space(unit(np.c_[a,.5*h]),unit(np.c_[b,.5*l]),u[held],w[held])
   ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
   np.save(path,ans)
exec(Path('score47.py').read_text().split('from paired47 import *')[1].split('results={}')[0])
def detail(x):
 comp=np.stack([np.delete(x,j,axis=2).max(2) for j in range(10)],2)
 tau=np.array([np.nextafter(np.quantile(b[mask],.95,method='higher'),np.inf) for b in (x-comp)[:,c]])
 a=[]
 for i in range(11):
  sel=(np.searchsorted(words,W[test])+i)%11+1
  j=np.searchsorted(ev,test)
  v=np.stack([x[sel,j],comp[sel,j],np.broadcast_to(tau[sel,None],(len(j),10))],2)
  yes=U[test,None]==USERS
  a.append([v[b].mean(0) for b in [yes,~yes]])
 return np.stack([a[0],np.mean(a[1:],0)])
res={}
for arm in ['A1','A2','A5','B3','B4']:
 rows=[];parts=[]
 for seed in [42,43,44]:
  x=np.mean([np.load(out/f'{seed}_{f}.npy')[int(arm=='A2')] if arm in ['A0','A2'] else np.load((dest if arm.startswith('B') else Path('paired53'))/f'{arm}_{seed}_{f}.npy') for f in range(3)],0)
  b=score(x)*100
  rows.append(np.stack([b[1],b[2:].mean(0),b[0]]))
  parts.append(detail(x))
 rows=np.array(rows)
 res[{'A1':'B0','A2':'B1','A5':'B2'}.get(arm,arm)]=dict(users=rows.mean(0).round(5).tolist(),seeds=rows.mean(2).round(5).tolist(),parts=np.mean(parts,0).round(7).tolist())
 print(arm,rows.mean((0,2)).round(4))
Path('summary54.json').write_text(json.dumps(res))
