import numpy as np,json,sys,wave
from pathlib import Path
root=Path(sys.argv[1])
out=root/'work/vr_response_audit'
rows=json.loads((root/'outputs/vr261119_10x40_raw_acc/mapping_44100/consistent_timebase/aligned_manifest_private.json').read_text(encoding='utf8'))['records']
for person in range(1,11):
    dest=out/f'h{person}.npz'
    if dest.exists():continue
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
            if r>=3:continue
            center=np.mean(rec['imu_interval'])
            grid=center+np.arange(-310,310)/1000
            inner=ts[(ts>=grid[0])&(ts<=grid[-1])]
            if grid[0]<ts[0] or grid[-1]>ts[-1] or len(inner)<2 or np.diff(inner).max()>=.05:continue
            X.append(np.stack([np.interp(grid,ts,imu[ti,k]) for k in (2,3,4)]))
            keys.append([w,r])
            if r>=3:continue
            t=center+np.arange(-14880,14880)/48000
            if t[0]<ht[0] or t[-1]>ht[-1]:continue
            loc=np.interp(t,ht,frames)
            start=int(loc[0]);stop=int(loc[-1])+2
            with wave.open(name+'_full_audio.wav','rb') as f:
                assert f.getframerate()==48000 and f.getsampwidth()==2
                if start<0 or stop>f.getnframes():continue
                f.setpos(start)
                y=np.frombuffer(f.readframes(stop-start),'<i2').reshape(-1,f.getnchannels())[:,0]/32768.
            Y.append(np.interp(loc,np.arange(start,stop),y))
            ix.append(len(X)-1)
    def st(a,n,h):
        win=np.hanning(n+1)[:-1]
        a=a-a.mean(-1,keepdims=True)
        a=np.pad(a,((0,0),(0,0),(n//2,n//2)))
        return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(a,n,axis=-1)[:,:,::h]*win,axis=-1)[...,:52]/win.sum()
    X=np.stack(X)[ix]
    A=st(np.stack(Y)[:,None],6144,480)
    Z=st(X,128,10)
    # discard padding frames and DC
    hz=np.arange(52)*1000/128
    def band(z):
        return np.stack([10*np.log10((abs(z[:,:,7:-7,(hz>k)&(hz<=k+50)])**2).mean(-1)+1e-18) for k in range(0,400,50)],-1)
    np.savez(dest,x=band(Z),a=band(A),keys=np.array(keys)[ix])
    print(person,len(X),flush=True)
