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
def stats(y):
    z=np.fft.rfft(y)
    z[4960:]=0
    a=np.fft.irfft(z,n=len(y))[::3].astype(np.float32)
    c,f,v,b,p=frame_features(a)
    return summarize(f,v,b,p,np.ones(len(v),bool))[0]
def frame_features(wave):
 n=1600;hop=320;nfft=4096
 if len(wave)<n:return np.empty(0),np.empty(0),np.empty(0,dtype=bool),np.empty((0,16)),np.empty(0)
 frame=np.lib.stride_tricks.sliding_window_view(wave,n)[::hop].copy();frame-=frame.mean(1,keepdims=True)
 rms=np.sqrt(np.mean(frame**2,axis=1)+1e-20);db=20*np.log10(rms);hann=np.hanning(n+1)[:-1].astype('float32')
 f=np.fft.rfft(frame*hann,n=nfft,axis=1);power=abs(f)**2;acf=np.fft.irfft(power,n=nfft,axis=1)[:,:n];acf/=np.maximum(acf[:,0:1],1e-20)
 f0=np.full(len(frame),np.nan,dtype='float32');period=np.zeros(len(frame),dtype='float32')
 for i,row in enumerate(acf):
  segment=row[32:321];peaks=np.flatnonzero((segment[1:-1]>segment[:-2])&(segment[1:-1]>segment[2:]))+1
  if len(peaks) and segment[peaks].max()>0:
   best=float(segment[peaks].max());lag=int(peaks[segment[peaks]>=.9*best][0]+32)
  else:lag=int(np.argmax(segment)+32)
  den=row[lag-1]-2*row[lag]+row[lag+1];delta=.5*(row[lag-1]-row[lag+1])/den if abs(den)>1e-12 else 0.;delta=float(np.clip(delta,-1,1))
  f0[i]=16000/(lag+delta);period[i]=row[lag]
 voiced=(period>=.45)&(db>=max(-75,db.max()-25))&(f0>=50)&(f0<=500)
 freq=np.fft.rfftfreq(nfft,1/16000);edges=np.linspace(50,490,17);bands=np.stack([power[:,(freq>=a)&(freq<b)].sum(1) for a,b in zip(edges[:-1],edges[1:])],1)
 clr=np.log(np.maximum(bands/np.maximum(bands.sum(1,keepdims=True),1e-20),1e-8));clr-=clr.mean(1,keepdims=True)
 centers=(np.arange(len(frame))*hop+(n-1)/2)/16000
 return centers,f0,voiced,clr,period

def summarize(f0,voiced,clr,period,mask):
 good=mask&voiced&np.isfinite(f0);result=np.full(39,np.nan,dtype='float32')
 if good.sum()<3:return result,False,int(good.sum())
 lf=np.log(f0[good]);q=np.quantile(lf,[.1,.25,.5,.75,.9]);pr=np.quantile(period[good],[.25,.5,.75]);
 result[:7]=[q[2],q[3]-q[1],q[0],q[4],pr[1],pr[2]-pr[0],good.sum()/max(int(mask.sum()),1)]
 pp=np.quantile(clr[good],[.25,.5,.75],axis=0);result[7:23]=pp[1];result[23:]=pp[2]-pp[0]
 return result,True,int(good.sum())


for person in range(1,11):
    dest=out/f'label{person}.npz'
    old=np.load(root/'work/vr_t8_repeat48000'/f'private{person}.npz')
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
            Y.append(stats(np.interp(loc,np.arange(start,stop),y)))
            ix.append(len(X)-1)
    w,r=np.array(keys).T
    assert len(set(map(tuple,keys)))==len(keys) and (r>=5).sum()==120 and (r[ix]<3).all() and min(np.bincount(w[ix],minlength=40))>=2
    assert np.array_equal(ix,old['ix']) and np.array_equal(w,old['w']) and np.array_equal(r,old['r'])
    np.savez(dest,Y=Y,ix=ix)
    print(person,np.isfinite(Y).all(1).sum(),flush=True)
