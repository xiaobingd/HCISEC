from core import *
out=Path('paired47')
out.mkdir(exist_ok=True)
words=np.unique(W[q])
pool=np.array([[[k for k in sorted(q[W[q]==l],key=lambda p:O[p]) if U[k]==i][:2] for i in USERS] for l in words])
test=np.setdiff1d(q,pool)
assert pool.shape==(11,10,2) and len(test)==427 and len(set(zip(U,W,O)))==len(U)
base=np.searchsorted(ev,reg)
same=np.searchsorted(ev,pool)
plans=np.concatenate([base[None],np.concatenate([np.repeat(base[None,:,:3],11,0),same[:,:,None]],2)])
assert not np.isin(ev[plans],np.r_[idx,cal,test]).any()
data=np.load('fit_audio_spectra_private.npz')
ra=np.load('registration_audio_seedset42_private.npz')
assert np.array_equal(data['indices'],idx) and np.array_equal(ra['indices'],reg.ravel()) and ra['valid'].all()
def calc(seed,fold):
    file=out/f'{seed}_{fold}.npy'
    if file.exists():return
    held=np.isin(w,folds[fold])
    n=np.load(f'normalization_fold{fold}_private.npz')
    assert np.array_equal(n['fit_indices'],idx[~held])
    mean,std=n['mean'][None,:,None],n['std'][None,:,None]
    a=ref['embeddings'][fold][held].astype(float)
    b=np.load(f'ref{fold}.npy').astype(float)
    m=ResidualPredictor(64,True)
    m.load_state_dict(load(f'tdnn_s{seed}_f{fold}_private.pt'))
    m.head[2]=nn.Identity()
    h1,h2=[unit(encode(m.eval(),j,mean,std)) for j in (idx[held],ev)]
    def branch(x,y,tag):
        _,z,_,anchor=space(x,y,u[held],w[held])
        ans=np.array([np.column_stack([dual_column(z,plan[j],anchor[j]) for j in range(10)]) for plan in plans])
        assert np.allclose(ans[0],np.load(f'{tag}_{seed}_{fold}.npy'),atol=1e-6)
        return ans
    acc=branch(a,b,'A0')
    td=branch(unit(np.c_[a,.5*h1]),unit(np.c_[b,.5*h2]),'A2')
    legal=np.flatnonzero(~held&data['valid'])
    def resize(t):
        t=F.interpolate(torch.tensor(t),size=(40,32),mode='bilinear',align_corners=True)
        a=t[legal]
        return ((t-a.mean((0,2,3),keepdim=True))/(3*a.std((0,2,3),keepdim=True).clamp_min(1e-6))).clamp(-1,1)
    x=resize(raw[np.r_[idx,ev]].reshape(-1,3,49,146)[:,:,:,4:-4])[len(idx):]
    y=resize(np.concatenate([data['audio'],ra['audio']]))[len(idx):]
    g,f=Generator(3,1),Generator(1,3)
    state=load(f's{seed}_f{fold}_w10_n200_private.pt')
    g.load_state_dict(state['G']);f.load_state_dict(state['F'])
    gen,cyc=np.zeros_like(acc),np.zeros_like(acc)
    for j in range(10):
        gg,ff=finetune(g,f,x[base[j,:3].ravel()],y[j*8:j*8+6],[seed,fold,j+1])
        with torch.no_grad():
            audio=torch.cat([gg(b) for b in x.split(32)])
            recon=torch.cat([ff(b) for b in audio.split(32)])
            cyc[:,:,j]=-(recon-x).abs().mean((1,2,3)).numpy()
            for k,plan in enumerate(plans):
                template=audio[plan[j].ravel()].mean(0)
                gen[k,:,j]=-(audio-template).abs().mean((1,2,3)).numpy()
        print(seed,fold,j+1,time.time(),flush=True)
    np.save(file,np.stack([acc,td,gen,cyc]))
if __name__=='__main__':
    for seed in (42,43,44):
        for fold in range(3):calc(seed,fold)
