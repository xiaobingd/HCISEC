import numpy as np,json,sys,wave
from pathlib import Path
root=Path(sys.argv[1])
out=root/'work/vr_strict26'
rows=json.loads((root/'outputs/vr261119_10x40_raw_acc/mapping_44100/consistent_timebase/aligned_manifest_private.json').read_text(encoding='utf8'))['records']
def spec(x,n,hop,fft,bins):
    w=np.hanning(n+1)[:-1]
    x=x-x.mean(-1,keepdims=True)
    y=np.pad(x,((0,0),(n//2,n//2)))
    a=np.lib.stride_tricks.sliding_window_view(y,n,axis=-1)[:,::hop]
    z=20*np.log10(np.maximum(1e-8,abs(np.fft.rfft(a*w,n=fft,axis=-1)[...,:bins])/w.sum()))
    for axis in [1,2]:
        t=np.linspace(0,z.shape[axis]-1,80)
        h=(t%1).reshape((1,80,1) if axis==1 else (1,1,80))
        z=(1-h)*np.take(z,t.astype(int),axis)+h*np.take(z,np.ceil(t).astype(int),axis)
    return np.swapaxes(z,1,2).astype(np.float32)
for person in range(1,11):
    dest=out/f'private{person}.npz'
    old=np.load(root/'work/vr_t8_repeat48000'/dest.name)
    groups={}
    for row in rows:
        if int(row['sample_id'].split('_')[0])==person:groups.setdefault(row['record_group'],[]).append(row)
    keys=[];X=[];Y=[];ix=[]
    for name,recs in groups.items():
        imu=np.loadtxt(name+'_full_imu.csv',delimiter=',',skiprows=1)
        clock=np.loadtxt(name+'_audio_timestamps.csv',delimiter=',',skiprows=1,usecols=(0,1,4))
        ht,hix=np.unique(clock[:,2],return_index=True)
        frames=clock[hix,:2].sum(1)
        assert np.all(np.diff(frames)>0)
        end=np.r_[np.diff(imu[:,1])!=0,True]
        offset=np.median(imu[end,1]-imu[end,0])
        imu=imu[imu[:,5]==0]
        ts,ti=np.unique(imu[:,0]+offset,return_index=True)
        for rec in recs:
            _,w,r=map(int,rec['sample_id'].split('_'))
            center=np.mean(rec['imu_interval'])
            grid=center+np.arange(-310,310)/1000
            inner=ts[(ts>=grid[0])&(ts<=grid[-1])]
            if grid[0]<ts[0] or grid[-1]>ts[-1] or len(inner)<2 or np.diff(inner).max()>=.05:continue
            X.append(spec(np.stack([np.interp(grid,ts,imu[ti,k]) for k in (2,3,4)]),128,10,512,205))
            keys.append([w,r])
            if r>=3:continue
            if not ((old['w'][old['ix']]==w)&(old['r'][old['ix']]==r)).any():continue
            t=center+np.arange(-14880,14880)/48000
            if t[0]<ht[0] or t[-1]>ht[-1]:continue
            loc=np.interp(t,ht,frames)
            start=int(loc[0]);stop=int(loc[-1])+2
            with wave.open(name+'_full_audio.wav','rb') as f:
                assert f.getframerate()==48000 and f.getsampwidth()==2
                if start<0 or stop>f.getnframes():continue
                f.setpos(start)
                y=np.frombuffer(f.readframes(stop-start),'<i2').reshape(-1,f.getnchannels())[:,0]/32768.
            Y.append(spec(np.interp(loc,np.arange(start,stop),y)[None],1536,480,1536,257))
            ix.append(len(X)-1)
    w,r=np.array(keys).T
    assert len(set(map(tuple,keys)))==len(keys) and (r>=5).sum()==120 and (r[ix]<3).all() and min(np.bincount(w[ix],minlength=40))>=2
    def encode(a,fit):
        a=np.stack(a)
        l,h=np.quantile(a[fit],[.01,.99])
        return np.rint(255*np.clip((a-l)/(h-l),0,1)).astype('uint8')
    # Fixed physical dB bounds for ACC, identical for all queries.
    x=np.rint(255*np.clip((np.stack(X)+150)/180,0,1)).astype('uint8')
    assert np.array_equal(x,old['x']) and np.array_equal(ix,old['ix']) and np.array_equal(encode(Y,slice(None)),old['y'])
    packs={}
    for K in (1,2):
        sel=np.sort(np.concatenate([p[np.argsort(r[ix][p])][:K] for j in range(40) for p in [np.flatnonzero(w[ix]==j)]]))
        packs[f'y{K}']=encode(np.stack(Y)[sel],slice(None))
        packs[f'i{K}']=np.array(ix)[sel]
    np.savez_compressed(dest,**packs)
    print(person,flush=True)