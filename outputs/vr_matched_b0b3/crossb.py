from core import *
query=np.flatnonzero(np.isin(W,gal)&(O>=2))
assert len(set(zip(U,W,O)))==len(U) and not np.isin(query,np.r_[idx,cal,reg.ravel()]).any()
ev=np.r_[reg.ravel(),cal,query]
ii=np.arange(80).reshape(10,4,2)
print(len(query),flush=True)
def calc(seed,fold):
    file=Path(f'B_{seed}_{fold}.npy')
    if file.exists():return np.load(file)
    held=np.isin(w,folds[fold])
    n=np.load(f'normalization_fold{fold}_private.npz')
    mean,std=n['mean'][None,:,None],n['std'][None,:,None]
    net=IdentityEncoder(8)
    net.load_state_dict(load(f'reference_fold{fold}_private.pt')['model'])
    m=ResidualPredictor(64,True)
    m.load_state_dict(load(f'tdnn_s{seed}_f{fold}_private.pt'))
    m.head[2]=nn.Identity()
    def branch(a,b):
        _,z,_,anchor=space(a,b,u[held],w[held])
        p=unit(unit(z[ii].mean(2))+anchor[:,None])
        return np.einsum('nd,ukd->knu',z[80:],p)
    base=branch(ref['embeddings'][fold][held].astype(float),encode(net.eval(),ev,mean,std))
    aux=branch(*[unit(encode(m.eval(),j,mean,std)) for j in (idx[held],ev)])
    data=np.load('fit_audio_spectra_private.npz')
    ra=np.load('registration_audio_seedset42_private.npz')
    assert np.array_equal(data['indices'],idx) and np.array_equal(ra['indices'],reg.ravel()) and ra['valid'].all()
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
    gen,cyc=np.zeros_like(base),np.zeros_like(base)
    for k in range(4):
        for j in range(10):
            pair=ii[j,k]
            gg,ff=finetune(g,f,x[pair],y[pair],[seed,fold,j+1])
            with torch.no_grad():
                template=gg(x[pair]).mean(0)
                scores=[]
                for b in x[80:].split(32):
                    audio=gg(b)
                    scores.append(torch.stack([-(audio-template).abs().mean((1,2,3)),-(ff(audio)-b).abs().mean((1,2,3))]))
                gen[k,:,j],cyc[k,:,j]=torch.cat(scores,1).numpy()
        print(seed,fold,k,time.time(),flush=True)
    result=np.stack([base,aux,gen,cyc])
    np.save(file,result)
    return result
if __name__=='__main__':
    for seed in (42,43,44):
        for fold in range(3):calc(seed,fold)
