from core import *
from pathlib import Path
out=Path('adapter26')
out.mkdir(exist_ok=True)
def adjusted(seed,fold,arm,extra):
    d=np.load(f't_{seed}_{fold}.npz')
    held=np.isin(w,folds[fold])
    assert np.array_equal(d['indices'],idx) and not held[d['batches']].any()
    n=np.load(f'normalization_fold{fold}_private.npz')
    assert np.array_equal(n['fit_indices'],idx[~held])
    mean,std=n['mean'][None,:,None],n['std'][None,:,None]
    base={5:'A1',6:'A4',7:'A3'}.get(arm,'A2')
    m=ResidualPredictor(64,True)
    m.load_state_dict(load(f'tdnn_s{seed}_f{fold}_private.pt' if base=='A2' else f'{base}_{seed}_{fold}.pt'))
    head=m.head[2].requires_grad_(False)
    m.head[2]=nn.Identity()
    m.eval()
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(64,16),nn.GELU(),nn.Linear(16,64))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    def adapt(x):return x+.5*net(x)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    train=np.zeros((len(idx),64),np.float32)
    train[~held]=encode(m,idx[~held],mean,std)
    def pair(h):
        z=F.normalize(h.view(10,2,2,64),dim=-1)
        def match(a,b):
            sim=a@b.transpose(-1,-2)
            mar=sim.diagonal(dim1=-2,dim2=-1)-sim.masked_fill(torch.eye(10,dtype=torch.bool),-2).amax(-1)
            return sim,mar
        p=F.normalize(z.mean(2),dim=-1).transpose(0,1)
        cross,mc=match(p,p.flip(0))
        _,ms=match(z[:,:,0].transpose(0,1),z[:,:,1].transpose(0,1))
        return cross,mc,ms
    for j in d['batches']:
        assert np.array_equal(u[j],np.repeat(USERS,4))
        words=w[j].reshape(10,2,2)
        assert (words==words[:1,:,:1]).all() and words[0,0,0]!=words[0,1,0]
        h=torch.tensor(train[j])
        a=adapt(h)
        s,mc,_=pair(a)
        loss=F.cross_entropy(s.flatten(0,1)*12,torch.arange(10).repeat(2))
        if arm>=3:
            ms=pair(h)[2]
            loss=loss+((ms-mc).relu()*(ms>0)).mean()
        if arm>=4:
            loss=loss+(F.huber_loss(head(a),head(h)) if arm!=5 else F.huber_loss(a,h))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return [unit(adapt(torch.tensor(encode(m,j,mean,std))).numpy()) for j in (idx[held],ev,extra)]
extra=np.flatnonzero(np.isin(W,gal)&(O>=2))
assert len(extra)==151 and not np.isin(extra,np.r_[idx,cal,reg.ravel()]).any()
for arm in range(2,8):
    for seed in (42,43,44):
        for fold in range(3):
            dest=out/f'S{arm}_{seed}_{fold}.npy'
            if dest.exists():continue
            h1,h2,h3=adjusted(seed,fold,arm,extra)
            held=np.isin(w,folds[fold])
            a=unit(np.c_[ref['embeddings'][fold][held].astype(float),.5*h1])
            b=unit(np.c_[np.load(f'ref{fold}.npy').astype(float),.5*h2])
            _,z,_,anchor=space(a,b,u[held],w[held])
            ii=np.searchsorted(ev,reg)
            np.savez(dest.with_suffix('.npz'),h1=h1,h2=np.vstack([h2[np.searchsorted(ev,np.r_[reg.ravel(),cal])],h3]))
            np.save(dest,np.column_stack([dual_column(z,ii[j],anchor[j]) for j in range(10)]))
        report(seed,f'adapter26/S{arm}')
