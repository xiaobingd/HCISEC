from pathlib import Path
for k in (1,2):
    root=Path(f'matched_low_k{k}')
    mask="""fit=np.zeros(len(r),dtype=bool)
for a in np.unique(u):
    for b in range(40):
        ix=np.flatnonzero((u==a)&(w==b)&(r<3))
        fit[ix[np.argsort(r[ix])[:K]]]=True
assert fit.sum()==400*K""".replace("K",str(k))
    e=Path('evaluate.py').read_text().split('        losses=np.stack(errors)')[0]
    e=e.replace("with np.load(out/f'private{i}", "with np.load(out.parent/f'private{i}").replace("fit=r<3",mask).replace("['T6','T3']","['T6']")
    e=e.replace("T=torch.tensor(x,dtype=torch.float32,device=device)/127.5-1","T=torch.from_numpy(x)").replace('batch=batch.contiguous','batch=(batch.float()/127.5-1).contiguous')
    e=e.replace("y,c=map(branch,zip(*pairs))","y,c=map(branch,zip(*pairs))\n            del pairs")
    (root/'extract.py').write_text(e)
    s=Path('c40_fixed.py').read_text().replace("f'private{i}","f'../private{i}").replace("fit=r<3",mask+"\ny=y[fit[r<3]]").replace("[1199,800,1200]",f"[{400*k},800,1200]")
    s=s.replace("X=torch.tensor(x.reshape(-1,240,80),dtype=torch.float32)/127.5-1","X=torch.from_numpy(x.reshape(-1,240,80))").replace("A=X[fit]","A=X[fit].float()/127.5-1").replace("net(b,torch.ones","net(b.float()/127.5-1,torch.ones")
    (root/'score.py').write_text(s)
    for name in ('extract','score','train'):
        compile((root/f'{name}.py').read_text(),name,'exec')
