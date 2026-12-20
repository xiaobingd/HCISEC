import numpy as np,json,sys,wave
from pathlib import Path
root=Path(sys.argv[1])
out=root/'work/vr_transfer_self'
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
    dest=out/f'm{person}.npz'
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
    def avg(z):return z.mean((0,2),keepdims=True)
    words=np.array(keys)[ix,0]
    wrong=np.arange(len(words))
    for word in range(40):
        ind=np.where(words==word)[0]
        wrong[ind]=np.roll(ind,1)
    B=abs(A)
    M=abs(Z)
    def corr(b):
        c=b-avg(b)
        d=M-avg(M)
        return avg(c*d)/np.sqrt(avg(c*c)*avg(d*d)+1e-24)
    coh=corr(B)
    mask=(coh>.15)&(coh>corr(B[wrong])+.05)
    H=avg(M*B)/(avg(B**2)+1e-16)
    mask[...,:2]=False
    rng=np.random.default_rng(170)
    curve=np.array([np.interp(np.arange(52),np.linspace(0,51,6),v) for v in rng.normal(0,.6,(3*len(X),6))]).reshape(len(X),3,1,52)
    delta=Z/(M+1e-15)*np.minimum(B*H,M)*mask*np.expm1(curve.clip(-1,1))
    frames=np.fft.irfft(delta*64,n=128)
    pad=np.zeros((*X.shape[:2],748))
    weight=np.zeros(748)
    win=np.hanning(129)[:-1]
    for j in range(frames.shape[2]):
        sl=slice(j*10,j*10+128)
        pad[:,:,sl]+=frames[:,:,j]*win
        weight[sl]+=win**2
    change=pad[:,:,64:-64]/weight[64:-64]
    def enc(x):return np.rint(255*np.clip((np.stack([spec(a,128,10,512,205) for a in x])+150)/180,0,1)).astype('uint8')
    real=enc(X)
    fake=enc(X+change)
    with np.load(root/'work/vr_persononly'/f'private{person}.npz') as d:
        assert np.array_equal(real,d['x'][d['ix']])
    print(person,len(X),mask.sum(),coh.max(),np.mean(fake!=real),flush=True)
    np.savez_compressed(dest,fake=fake,count=mask.sum(),frac=np.mean(fake!=real))
