from core import *
def identity_loss(pred, classifiers, users, words):
    z = F.normalize(pred, dim=1)
    ce = F.cross_entropy(16*z @ F.normalize(classifiers, dim=1).T, users-1)
    logits = z @ z.T / .1
    diagonal = torch.eye(len(z), dtype=torch.bool,device=z.device)
    same_user = users[:, None] == users
    positives = same_user & (words[:, None] != words)
    allowed = ~same_user | positives
    normalizer = torch.logsumexp(logits.masked_fill(~allowed | diagonal, -torch.inf), 1)
    assert positives.any(1).all()
    return ce + .1 * (normalizer - (logits*positives).sum(1)/positives.sum(1)).mean()


X=torch.tensor(raw,device='cuda')
e=X.reshape(-1,3,49,146)[:,:,9:40].exp().mean((1,2))
start=e.unfold(1,27,1).mean(-1).argmax(1)
for mode in ['peak','full','center']:
 A=X if mode=='full' else X.gather(2,((start if mode=='peak' else start*0+60)[:,None,None]+torch.arange(27,device='cuda')) .expand(-1,147,-1))
 for seed in (42,43,44):
    scores=[]
    for f in range(3):
        d=np.load(f't_{seed}_{f}.npz')
        held=np.isin(w,folds[f])
        assert not held[d['batches']].any()
        tr=A[idx[~held]]
        x=(A-tr.mean((0,2),keepdim=True))/tr.std((0,2),keepdim=True).clamp_min(.001)
        torch.manual_seed(seed)
        m=IdentityEncoder(8).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.0003)
        mask=torch.ones(64,A.shape[2],device='cuda',dtype=torch.bool)
        for j in d['batches']:
            z=m(x[idx[j]],mask[:40])
            loss=identity_loss(z,m.classifier.weight,torch.tensor(u[j],device='cuda').long(),torch.tensor(w[j],device='cuda').long())
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        with torch.no_grad():
            m.eval()
            h=torch.cat([m(v,mask[:len(v)]) for v in x.split(64)]).cpu().numpy().astype(float)
        _,b,_,anchor=space(h[idx[held]],h[ev],u[held],w[held])
        ii=np.searchsorted(ev,reg)
        scores.append(np.column_stack([dual_column(b,ii[j],anchor[j]) for j in range(10)]))
    s=np.mean(scores,0)
    s-=np.stack([np.delete(s,j,1).max(1) for j in range(10)],1)
    rows=[]
    for stage,a,b in trials:
        c=s[np.searchsorted(ev,a)]
        tau=np.nextafter(np.quantile(c[U[a,None]!=USERS],.95,method='higher'),np.inf)
        rows.append([[m[k] for k in ['FAR','FRR','HTER','EER','AUC']] for j in USERS for m in [independent_metrics(U[b]==j,s[np.searchsorted(ev,b),j-1],tau)]])
    z=np.array([rows[0],np.mean(rows[1:],0)])*100
    np.save(f'win32_{mode}_{seed}.npy',z)
    print(mode,seed,z.mean(1),flush=True)
