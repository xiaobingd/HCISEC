from core import *
query=np.flatnonzero(np.isin(W,gal)&(O>=2))
assert len(query)==151 and not np.isin(query,np.r_[idx,cal,reg.ravel()]).any()
ev=np.r_[reg.ravel(),cal,query]
ii=np.arange(80).reshape(10,4,2)
arms=['A0','A2']+['S'+str(i) for i in range(2,8)]
res=[]
for arm in arms:
    rows=[]
    for seed in (42,43,44):
        hist=json.loads(Path(('adapter26/' if arm[0]=='S' else '')+f'{arm}_{seed}.json').read_text())
        def metrics(z):return [z[k] for k in ['FAR','FRR','HTER','EER','AUC']]
        parts=[np.array([np.mean([metrics(r) for r in hist if r['stage']==stage and r['user']==i],0) for i in USERS]) for stage in ('history','dev')]
        scores=[]
        for fold in range(3):
            held=np.isin(w,folds[fold])
            n=np.load(f'normalization_fold{fold}_private.npz')
            mean,std=n['mean'][None,:,None],n['std'][None,:,None]
            net=IdentityEncoder(8)
            net.load_state_dict(load(f'reference_fold{fold}_private.pt')['model'])
            a,b=ref['embeddings'][fold][held].astype(float),encode(net.eval(),ev,mean,std)
            if arm.startswith('S'):
                h=np.load(f'adapter26/{arm}_{seed}_{fold}.npz')
                a,b=unit(np.c_[a,.5*h['h1']]),unit(np.c_[b,.5*h['h2']])
            elif arm!='A0':
                m=ResidualPredictor(64,True)
                file=f'tdnn_s{seed}_f{fold}_private.pt' if arm=='A2' else ('gap_out/' if arm[0]=='G' else '')+f'{arm}_{seed}_{fold}.pt'
                m.load_state_dict(load(file))
                m.head[2]=nn.Identity()
                h1,h2=[unit(encode(m.eval(),j,mean,std)) for j in (idx[held],ev)]
                a,b=unit(np.c_[a,.5*h1]),unit(np.c_[b,.5*h2])
            z=space(a,b,u[held],w[held])[1]
            scores.append(np.einsum('nd,ukd->knu',z[80:],unit(z[ii].mean(2))))
        s=np.mean(scores,0)
        s=s-np.stack([np.delete(s,j,axis=2).max(2) for j in range(10)],2)
        cut=np.nextafter(np.quantile(s[:,:len(cal)][:,U[cal,None]!=USERS],.95,method='higher'),np.inf)
        tmp=[]
        for shift in range(4):
            a=s[[(gal.index(v)+shift)%4 for v in W[query]],len(cal)+np.arange(len(query))]
            tmp.append([metrics(independent_metrics(U[query]==j+1,a[:,j],cut)) for j in range(10)])
        rows.append(parts+[tmp[0],np.mean(tmp[1:],0)])
    for stage,d in enumerate(np.array(rows).transpose(1,0,2,3)):
        for i,row in enumerate(np.concatenate([d.mean((0,1))[None],d.mean(1),d.mean(0)])):
            print('R',arm,stage,i,*np.round(row*100,4))
