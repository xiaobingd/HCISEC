import json, sys
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
root=Path(sys.argv[1]).resolve()
name='vr_esmb_alignment_recut'
p=root/'outputs/vr261119_10x40_raw_acc/mapping_44100/consistent_timebase/aligned_manifest_private.json'
rows=[r for r in json.loads(p.read_text(encoding='utf8'))['records'] if r['sample_id'].startswith('01_') and r['repeat_id']<=5]
groups={}
for r in rows:
    groups.setdefault(r['record_group'],[]).append(r)
acc=[]; audio=[]; old=[]; ids=[]; starts=[]
for path,recs in groups.items():
    stem=Path(path)
    def source(suffix):
        return stem.with_name(stem.name+suffix)
    imu=np.genfromtxt(source('_full_imu.csv'),delimiter=',',names=True)
    clock=np.genfromtxt(source('_audio_timestamps.csv'),delimiter=',',names=True)
    frames=clock['frame_offset']+clock['frames']
    ht=clock['host_callback_perf_counter_s']
    order=np.argsort(ht,kind='stable')
    ht,ix=np.unique(ht[order],return_index=True)
    frames=frames[order][ix]
    assert np.all(np.diff(frames)>0)
    fs,pcm=wavfile.read(source('_full_audio.wav'))
    assert fs==48000
    pcm=(pcm if pcm.ndim==1 else pcm[:,0]).astype(np.float32)/32768
    hosts=imu['host_read_perf_counter_s']
    dev=imu['imu_sample_time']
    ends=np.r_[hosts[1:]!=hosts[:-1],True]
    offset=np.median(hosts[ends]-dev[ends])
    valid=imu['offscale_flags']==0
    ts,ix=np.unique(dev[valid]+offset,return_index=True)
    for r in recs:
        center=np.mean(r['imu_interval'])
        start=center-.4
        grid=start+np.arange(800)/1000
        ag=start+np.arange(12800)/16000
        assert grid[0]>=ts[0] and grid[-1]<=ts[-1] and ag[0]>=ht[0] and ag[-1]<=ht[-1]
        assert np.diff(ts[(ts>=grid[0])&(ts<=grid[-1])]).max()<.05
        x=np.stack([np.interp(grid,ts,imu['accel_'+axis][valid][ix]) for axis in 'xyz'])
        mapped=np.interp([ag[0],ag[-1]],ht,frames)
        left,right=int(mapped[0])-48,int(np.ceil(mapped[-1]))+49
        assert 0<=left<right<=len(pcm)
        cut=signal.resample_poly(pcm[left:right],1,3)
        y=np.interp((np.interp(ag,ht,frames)-left)/3,np.arange(len(cut)),cut)
        old_fs,old_pcm=wavfile.read(r['audio_file'])
        assert old_fs==48000
        o=signal.resample_poly((old_pcm if old_pcm.ndim==1 else old_pcm[:,0]).astype(float)/32768,1,3)
        pad=max(0,12800-len(o))
        o=np.pad(o,(pad//2,pad-pad//2))
        mid=(len(o)-12800)//2
        acc.append(x);audio.append(y);old.append(o[mid:mid+12800]);ids.append(r['sample_id']);starts.append(start)
ids=np.array(ids)
assert len(ids)==200 and len(set(ids))==200
fields=np.array([list(map(int,i.split('_'))) for i in ids])
train=fields[:,2]<3
def env(x,fs):
    f=signal.sosfiltfilt(signal.butter(4,[100,400],fs=fs,btype='bandpass',output='sos'),x,axis=-1)
    p=f*f
    if p.ndim==3:p=p.sum(1)
    return np.log(uniform_filter1d(p,fs//20,axis=-1)[:,::fs//100]+1e-12)
a=env(np.array(acc),1000); b=env(np.array(audio),16000); o=env(np.array(old),16000)
def cor(x,y):
    x=x-x.mean(1,keepdims=True); y=y-y.mean(1,keepdims=True)
    return (x*y).sum(1)/np.maximum(1e-12,np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
def compare(y,lag,select):
    ix=np.flatnonzero(select)
    wrong=np.array([next(j for j in ix if j!=i and fields[j,1]==fields[i,1]) for i in ix])
    t=np.arange(15,65)
    genuine=cor(a[ix][:,t],y[ix][:,t+lag])
    impostor=cor(a[ix][:,t],y[wrong][:,t+lag])
    shifted=cor(a[ix][:,t],y[ix][:,t+12 if lag<=0 else t-12])
    return dict(correct=float(genuine.mean()),wrong_repeat=float(impostor.mean()),artificial_shift_120ms=float(shifted.mean()),correct_beats_wrong=float((genuine>impostor).mean()))
lag=max(range(-10,11),key=lambda z: (lambda d:d['correct']-d['wrong_repeat'])(compare(b,z,train)))
summary=dict(samples=200,train=int(train.sum()),held_out=int((~train).sum()),lag_ms_audio_relative_to_acc=10*lag,old=compare(o,0,~train),shared=compare(b,0,~train),corrected=compare(b,lag,~train))
np.savez_compressed(root/'work'/name/'recut_private.npz',sample_id=ids,acc=np.asarray(acc,dtype='float32'),audio=np.asarray(audio,dtype='float32'),train=train,host_start=starts,lag_ms=10*lag)
(root/'outputs'/name/'alignment.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary))

