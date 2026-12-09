import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import periodogram
from scipy.spatial.distance import cdist

ROOT=Path(r'D:\Codex\HCISEC')
OUT=ROOT/'outputs/vr261209_relative_response'
rows=json.loads((ROOT/'outputs/vr261119_10x40_raw_acc/phrase_auth/source_manifest_private.json').read_text(encoding='gb18030'))
from scipy.io import wavfile
groups=defaultdict(list)
for row in rows:
    u,w,k=map(int,row['sample_id'].split('_'))
    if k<3:
        p=Path(row['audio_file'])
        groups[p.parent.parent/row['record_group']].append((u-1,w,k,p))

def spectrum(x,fs):
    n=round(fs*.1)
    hop=round(fs*.02)
    windows=np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::hop]
    f,p=periodogram(windows,fs,window='hann',axis=-1)
    bands=np.stack([p[..., (f>=b)&(f<b+30)].sum(-1)*(f[1]-f[0]) for b in range(100,400,30)],axis=-1)
    return bands

acc=np.empty((10,40,3,3,10))
audio={rate:np.empty((10,40,3,10)) for rate in (48000,44100)}
for stem,items in groups.items():
    def file(s):
        return stem.with_name(stem.name+s)
    meta=json.loads(file('_meta.json').read_text(encoding='utf-8-sig'))
    by_name={Path(s['audio_file']).name:s for s in meta['segments']}
    cb=pd.read_csv(file('_audio_timestamps.csv'))
    frames=(cb.frame_offset+cb.frames).to_numpy()
    host=cb.host_callback_perf_counter_s.to_numpy()
    imu=pd.read_csv(file('_full_imu.csv'))
    latest=imu.groupby('host_read_perf_counter_s').imu_sample_time.max()
    delta=np.median(latest.index.to_numpy()-latest.to_numpy())
    imu=imu[imu.offscale_flags==0].drop_duplicates('imu_sample_time').sort_values('imu_sample_time')
    t=imu.imu_sample_time.to_numpy()+delta
    x=imu[['accel_x','accel_y','accel_z']].to_numpy()
    for u,w,k,path in items:
        s=by_name[path.name]
        lo,hi=np.interp(np.array([s['start_audio_s'],s['end_audio_s']])*48000,frames,host)
        fs,p=wavfile.read(path)
        assert fs==48000 and p.dtype==np.int16
        if p.ndim==2:
            p=p[:,0]
        grid=np.arange(max(t[0],lo),min(t[-1],hi),.001)
        assert len(grid)>=100
        acc[u,w,k]=np.median(spectrum(np.stack([np.interp(grid,t,c) for c in x.T],axis=1),1000),axis=0)
        for rate,a in audio.items():
            a[u,w,k]=np.median(spectrum(p.astype(float)/32768,rate),axis=0)

def run(a):
    metrics=defaultdict(list)
    for k in range(3):
        support=[j for j in range(3) if j!=k]
        floor=lambda x:np.maximum(np.quantile(x,.01,axis=(0,1,2))*.1,1e-24)
        lx=np.log(acc+floor(acc[:,:,support]))
        la=np.log(a+floor(a[:,:,support]))
        for name in ('ACC','Audio','response','centered','wrong_repeat','wrong_user','support_mean'):
            if name=='ACC':
                z=lx
            elif name=='Audio':
                z=la
            else:
                teacher=la.copy()
                if name=='wrong_repeat':
                    teacher[:,:,support]=la[:,:,support[::-1]]
                    teacher[:,:,k]=la[:,:,support[0]]
                elif name=='wrong_user':
                    teacher=np.roll(la,1,axis=0)
                elif name=='support_mean':
                    teacher=np.broadcast_to(la[:,:,support].mean(2,keepdims=True),la.shape)
                response=lx-teacher[:,:,:,None,:]
                if name=='centered':
                    response=response-response.mean(-1,keepdims=True)
                z=response
            z=z.reshape(10,40,3,-1)
            train=z[:,:,support]
            scale=train.std((0,1,2)).clip(1e-9)
            proto=train.mean(2)/scale
            query=z[:,:,k]/scale
            for w in range(40):
                d=cdist(query[:,w],proto[:,w])/np.sqrt(z.shape[-1])
                own=d.diagonal()
                other=d[~np.eye(10,dtype=bool)].reshape(10,9)
                hit=np.isclose(d,d.min(1,keepdims=True),rtol=0,atol=1e-12)
                metrics[name].append(np.column_stack((own,other.mean(1),hit.diagonal()/hit.sum(1),
                  ((other>own[:,None])+0.5*(other==own[:,None])).mean(1))))
    result={}
    for name,m in metrics.items():
        by_user=np.mean(m,axis=0)
        result[name]={'within':float(by_user[:,0].mean()),'between':float(by_user[:,1].mean()),
                      'top1':float(by_user[:,2].mean()),'pair_win':float(by_user[:,3].mean()),
                      'positive_users':int((by_user[:,1]>by_user[:,0]).sum()),
                      'per_user_top1':by_user[:,2].tolist()}
    return result

out=dict(protocol='Registration only, 10 users x 40 words x 3 takes, leave one take out',
    status='exploratory utterance-level PSD; physical timing and frequency response unverified',
    evaluation_audio_reads=0,real_recordings=1200,
    by_pcm_rate={rate:run(a) for rate,a in audio.items()})
(OUT/'e1_exploratory_public.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps({r:{m:round(v['top1']*100,2) for m,v in s.items()} for r,s in out['by_pcm_rate'].items()}))

