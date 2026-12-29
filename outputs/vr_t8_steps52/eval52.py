from pathlib import Path
import os,sys,json
p=Path('t8_steps52')
step=int(sys.argv[1])
cache=p/f'err{step}.npy'
gatepath=Path('../vr_complement_gate').resolve()
if not cache.exists():
    exec(Path('evaluate.py').read_text().split('chunks=[]')[0])
    torch.set_num_threads(1)
    state=torch.load(p/f'c{step}.pt',map_location='cpu',weights_only=True)
    g=Forward2D().eval()
    f=GeneratorAudioToAcc(1,64,3,upsample='resize').eval()
    g.load_state_dict(state['g']);f.load_state_dict(state['f'])
    lo,hi=state['bounds'].tolist()
    del state
    verify=np.load(gatepath/'private.npz')
    data=[]
    offset=0
    with torch.inference_mode():
        for i in range(1,11):
            d=np.load(f'private{i}.npz')
            w,r=d['w'],d['r']
            sl=slice(offset,offset+len(w));offset+=len(w)
            assert np.array_equal(w,verify['w'][sl]) and np.array_equal(r,verify['r'][sl]) and (verify['u'][sl]==i).all()
            x=torch.tensor(d['x']).float()/127.5-1
            def gen(b):return g((2*(b-lo)/(hi-lo)-1).clamp(-1,1))
            if i==1:
                assert (r[d['ix']]<3).all()
                reg=torch.cat([gen(b) for b in x[d['ix']].split(2)])
                target=torch.tensor(d['y']).float()/127.5-1
                print('registration audio L1',float((reg-target).abs().mean()),flush=True)
                ref=torch.stack([reg[w[d['ix']]==j].mean(0) for j in range(40)])
                grid=[target[(w[d['ix']]==0)&(r[d['ix']]==0)][0,0],gen(x[(w==0)&(r==0)])[0,0]]
            row=np.zeros((len(w),2))
            if step==300:row=-verify['T8'][0,sl,2:4].copy()
            batches=np.array_split(np.flatnonzero(r>=3),100) if step!=300 else ([np.flatnonzero((w==0)&(r==5))] if i<=2 else [])
            for ids in batches:
                b=x[ids];a=gen(b);c=(f(a)+1)*.5*(hi-lo)+lo
                row[ids,0]=(a-ref[w[ids]]).abs().mean((1,2,3)).numpy()
                row[ids,1]=(c-b).abs().mean((1,2,3)).numpy()
                if i<=2:
                    for h,j in enumerate(ids):
                        if w[j]==0 and r[j]==5:grid.extend([a[h,0],c[h,2]])
            data.append(row)
            print('evaluated',i,flush=True)
    assert offset==3199
    np.save(p/f'grid{step}.npy',torch.stack(grid).numpy())
    np.save(cache,np.concatenate(data))
    os.execv(sys.executable,[sys.executable,*sys.argv])
import numpy as np
errors=np.load(cache)
script=(gatepath/'ablate.py').read_text()
script=script.replace("D['Shift']=", "D['T8'][0,:,2:4]=-errors; D['Shift']=")
script=script.split("(root/'third.json')")[0]
scope=dict(__file__=str(gatepath/'ablate.py'),errors=errors)
exec(script,scope)
out=scope['out']
u,w,r=[scope[k] for k in ('u','w','r')]
raw=np.load(gatepath/'private.npz')['T8']
if step==300:
    print('two preview rows delta',np.abs(errors[r>=3]+raw[0,r>=3,2:4]).max())
    assert np.allclose(errors[r>=3],-raw[0,r>=3,2:4],atol=1e-5)
    assert out['Errors_capped']['rows']['U01'][:2]==[80,2]
res={'step':step}
for k in ['ACC_capped','Errors_capped']:
    row=out[k]['rows']['U01']
    res[k]=dict(FA=row[0],FR=row[1],FAR=row[0]/1080,FRR=row[1]/120,EER=row[7])
cal=(u!=1)&(r>=3)&(r<5)
z=(errors-errors[cal].mean(0))/errors[cal].std(0)
for key,v in zip(['audio','cycle','joint'],[errors[:,0],errors[:,1],z.mean(1)]):
    pos=v[(r>=5)&(u==1)]
    neg=v[(r>=5)&(u!=1)]
    win=np.mean([np.mean(v[(w==w[j])&(r>=5)&(u!=1)]>v[j]) for j in np.flatnonzero((r>=5)&(u==1))])
    res[key]=[float(pos.mean()),float(neg.mean()),float(win)]
grid=np.load(p/f'grid{step}.npy')
res['example_registration_L1']=float(abs(grid[0]-grid[1]).mean())
print(res)
(p/f'res{step}.json').write_text(json.dumps(res))
