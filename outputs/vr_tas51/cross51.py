from core import *
keys=['FAR','FRR','HTER','EER','AUC']
ii=np.searchsorted(ev,reg)
c=np.searchsorted(ev,cal)
test=np.searchsorted(ev,q)
import tas51 as tas50
from collections import Counter
alpha=[0,.25,.5,.75,1]
selected={}
ans={}
for seed in [42,43,44]:
 for arm in ['A1','A2']:
    if arm=='A0' and seed!=42:continue
    rows=[[[] for i in USERS] for _ in range(6)]
    ds=[dict(np.load(f'tas50_private/{arm}_{seed}_{f}.npz')) for f in range(3)]
    for omit in USERS:
        bg=(omit+np.arange(2))%10+1
        people=np.setdiff1d(USERS,np.r_[omit,bg])
        assert len(people)==7 and not np.isin(U[reg[people-1]],np.r_[bg,omit]).any()
        choices=selected.setdefault(arm,[])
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
            scores[0]=(z@p.reshape(14,-1).T).reshape(len(z),7,2).max(2)
            out.append(scores)
        raw,_,tas=np.mean(out,0)
        def margins(ids):
            ci=np.searchsorted(ev,ids[np.isin(U[ids],bg)])
            assert len(ci)>0
            # pooled scale for common global decision
            def norm(v):
                return (v-v[ci].mean())/max(v[ci].std(),1e-7)
            l,r=norm(raw),norm(tas)
            s=np.stack([(1-a)*l+a*r for a in alpha])
            tau=np.quantile(s[:,ci],.95,axis=(1,2),method='higher')
            return s-np.nextafter(tau,np.inf)[:,None,None]
        devloss=[]
        for _,ca,va in trials[1:]:
            v=margins(ca)[:,np.searchsorted(ev,va)]
            neg=np.isin(U[va],bg)
            pos=U[va,None]==people
            devloss.append(np.stack([(v[:,neg]>=0).mean((1,2)),(v[:,pos]<0).mean(1)],1))
        risk=np.mean(devloss,0)
        sel=min([1,2,3],key=lambda i:(max(risk[i]-risk[0]),risk[i].mean(),i))
        choices.append(alpha[sel])
        scores=margins(cal)
        for b,s in enumerate([*scores,scores[sel]]):
            for j,i in enumerate(people):
                keep=(U[q]==i)|(U[q]==omit)
                rows[b][i-1].append((U[q][keep]==i,s[test[keep],j]))
    for name,rr in zip(['raw','q25','q50','q75','tas','dev'],rows):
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
ans['weights']=selected
Path('cross51.json').write_text(json.dumps(ans,separators=(',',':')))
