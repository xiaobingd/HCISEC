from core import *
exec(Path('paired47.py').read_text().split('data=np.load')[0])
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
for arm in ['A0','A1','A2','A3','A4','A5']:
 rows=[];parts=[]
 for seed in [42,43,44]:
  x=np.mean([np.load(out/f'{seed}_{f}.npy')[int(arm=='A2')] if arm in ['A0','A2'] else np.load(f'paired53/{arm}_{seed}_{f}.npy') for f in range(3)],0)
  b=score(x)*100
  rows.append(np.stack([b[1],b[2:].mean(0)]))
  parts.append(detail(x))
 rows=np.array(rows)
 res[arm]=dict(users=rows.mean(0).round(5).tolist(),seeds=rows.mean(2).round(5).tolist(),parts=np.mean(parts,0).round(7).tolist())
 print(arm,rows.mean((0,2)).round(4))
Path('summary53.json').write_text(json.dumps(res))
