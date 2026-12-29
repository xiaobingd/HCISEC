from core import *
keys=['FAR','FRR','HTER','EER','AUC']
ii=np.searchsorted(ev,reg)
c=np.searchsorted(ev,cal)
test=np.searchsorted(ev,q)
import tas50
ans={}
for seed in [42,43,44]:
 for arm in ['A0','A1','A2']:
    if arm=='A0' and seed!=42:continue
    rows=[[[] for i in USERS] for _ in range(3)]
    ds=[dict(np.load(f'tas50_private/{arm}_{seed}_{f}.npz')) for f in range(3)]
    for omit in USERS:
        people=USERS[USERS!=omit]
        out=[]
        for data in ds:
            z=data['z']
            p=data['p'][people-1]
            R=z[ii[people-1]]
            E,Q=[],[]
            for i in range(4):
                for j in range(4):
                    if i!=j:
                        E.append(R[:,i].mean(1))
                        Q.append(R[:,j,0])
                        E.append(R[:,i].mean(1))
                        Q.append(R[:,j,1])
            bank=tas50.trainbank(np.array(E),np.array(Q))
            scores=np.maximum(*[tas50.evaluate(y,z,bank) for y in p.transpose(1,0,2)])
            scores=scores.astype(float)
            scores[0]=(z@p.reshape(18,-1).T).reshape(len(z),9,2).max(2)
            out.append(scores)
        for b,s in enumerate(np.mean(out,0)):
            mask=(U[cal,None]!=people)&(U[cal,None]!=omit)
            tau=np.nextafter(np.quantile(s[c][mask],.95,method='higher'),np.inf)
            for j,i in enumerate(people):
                keep=(U[q]==i)|(U[q]==omit)
                rows[b][i-1].append((U[q][keep]==i,s[test[keep],j]-float(tau)))
    for name,rr in zip(['raw','as','tas'],rows):
        vals=[]
        for row in rr:
            y,x=map(np.concatenate,zip(*row))
            m=independent_metrics(y,x,0)
            vals.append([m[k]*100 for k in keys])
        print(seed,arm,name,np.mean(vals,0).round(4),flush=True)
        ans.setdefault(arm+'_'+name,[]).append(vals)
for k,v in ans.items():
    a=np.array(v)
    ans[k]=dict(users=a.mean(0).round(4).tolist(),seeds=a.mean(1).round(4).tolist())
    if k.endswith('raw'):
        prev=json.loads(Path('cross49.json').read_text())[k[:2]+'_anchor']['users'][1]
        print(k,'max baseline difference',abs(np.array(prev)-a.mean(0)).max())
Path('cross50.json').write_text(json.dumps(ans,separators=(',',':')))
