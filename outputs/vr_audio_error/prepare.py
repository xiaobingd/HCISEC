import numpy as np,json,sys,wave
from pathlib import Path
root=Path(sys.argv[1])
out=root/'work/vr_audio_error'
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
    if dest.exists():continue
    old=np.load(root/'work/vr_persononly'/dest.name)
    groups={}
    for row in rows:
        if int(row['sample_id'].split('_')[0])==person:groups.setdefault(row['record_group'],[]).append(row)
    keys=[];X=[];Y=[];ix=[]
    for name,recs in groups.items():
        clock=np.loadtxt(name+'_audio_timestamps.csv',delimiter=',',skiprows=1,usecols=(0,1,4))
        ht,hix=np.unique(clock[:,2],return_index=True)
        frames=clock[hix,:2].sum(1)
        assert np.all(np.diff(frames)>0)
        for rec in recs:
            _,w,r=map(int,rec['sample_id'].split('_'))
            center=np.mean(rec['imu_interval'])
            if not ((old['w']==w)&(old['r']==r)).any():continue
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
            keys.append((w,r))
    index={k:i for i,k in enumerate(keys)}
    y=np.stack(Y)[[index[k] for k in zip(old['w'],old['r'])]]
    lo,hi=np.quantile(y[old['ix']],[.01,.99])
    enc=np.rint(255*np.clip((y-lo)/(hi-lo),0,1)).astype('uint8')
    assert np.array_equal(enc[old['ix']],old['y'])
    np.savez(dest,y=y,lo=lo,hi=hi)
    print(person,len(y),flush=True)