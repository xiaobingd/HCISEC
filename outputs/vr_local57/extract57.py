import numpy as np, sys,json,wave
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments/audio_phonetic_cross_content_20261127'))
from clock_mapping import clock_regions,map_receptive_centers
p=root/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic'
d=np.load(p/'acc_private.npz')
u,w,t=[d[k] for k in ('user','word','starts')]
idx=np.flatnonzero(np.isin(w,[0,10,7,13,15,4,6,2,5,14,1,11]))
assert len(idx)==621
Y=np.full((len(idx),146,3),np.nan,np.float32)
seen=set()
for rec in json.loads((p/'recordings_private.json').read_text('utf8')):
 i,j=rec['user'],rec['word']
 if j not in w[idx]:continue
 a=Path(rec['stem'])
 meta=json.loads(a.with_name(a.name+'_meta.json').read_text('utf-8-sig'))
 z=np.load(p/'teacher_records'/f'u{i:02}_w{j:02}_private.npz')
 sr,regions,_=clock_regions(z['clock_frame_end'],z['clock_host'])
 assert sr==44100
 with wave.open(str(a.parent/meta['full_audio'])) as f:
  assert f.getsampwidth()==2 and f.getframerate()==48000
  pcm=np.frombuffer(f.readframes(f.getnframes()),'<i2')[::f.getnchannels()]
 n=4410
 x=np.lib.stride_tricks.sliding_window_view(pcm,n)[::882].astype(float)
 x-=x.mean(1,keepdims=True)
 power=(x*x).mean(1)
 host,_=map_receptive_centers(np.arange(len(x))*882+2204.5,2204.5,regions)
 vals=np.full((len(x),3),np.nan)
 for start in range(0,len(x),64):
  y=x[start:start+64]
  spec=abs(np.fft.rfft(y*np.hanning(n),16384))**2
  ac=np.fft.irfft(spec)[:,:885]
  ac/=np.maximum(ac[:,:1],1e-8)
  for k,row in enumerate(ac):
   r=start+k
   if power[r]<4*np.quantile(power,.2):continue
   peaks=np.where((row[89:883]>row[88:882])&(row[89:883]>=row[90:884]))[0]+89
   if not len(peaks):continue
   lag=peaks[row[peaks]>=.9*row[peaks].max()][0]
   if row[lag]<.45:continue
   pitch=sr/lag
   vals[r,[0,2]]=np.log(pitch),row[lag]
   s=spec[k,:750]
   peaks=np.where((s[1:-1]>s[:-2])&(s[1:-1]>s[2:])&(s[1:-1]>s.max()*.001))[0]+1
   hz=peaks*sr/16384
   diff=np.diff(hz)
   good=diff[(diff>=50)&(diff<=500)]
   if len(good)>=2:vals[r,1]=np.log(np.median(good))
 for h in np.where((u[idx]==i)&(w[idx]==j))[0]:
  assert h not in seen
  seen.add(h)
  times=t[idx[h]]+.05+np.arange(146)*.02
  dist=abs(times[:,None]-host)
  dist[~np.isfinite(dist)]=np.inf
  ok=dist.min(1)<.0101
  Y[h,ok]=vals[dist.argmin(1)[ok]]
assert len(seen)==621
print(np.isfinite(Y).sum((0,1)),np.isfinite(Y).any(1).sum(0))
np.savez_compressed(Path(__file__).with_name('labels57.npz'),idx=idx,Y=Y)
