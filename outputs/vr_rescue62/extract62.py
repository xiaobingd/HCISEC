import numpy as np, sys,json,wave
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments/audio_phonetic_cross_content_20261127'))
from clock_mapping import clock_regions,map_receptive_centers
p=root/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic'
d=np.load(p/'acc_private.npz')
u,w,t=[d[k] for k in ('user','word','starts')]
idx=np.flatnonzero(np.isin(w,[25,26,27,28,29,12,19,32,37,38,39,16,17,33,34]))
assert len(idx)==844
Y=np.full((len(idx),25),np.nan,np.float32)
seen=set()
for rec in json.loads((p/'recordings_private.json').read_text('utf8')):
 i,j=rec['user'],rec['word']
 if j not in w[idx]:continue
 a=Path(rec['stem'])
 meta=json.loads(a.with_name(a.name+'_meta.json').read_text('utf-8-sig'))
 import csv
 with open(a.with_name(a.name+'_audio_timestamps.csv'),encoding='utf-8-sig') as fp:
  rows=list(csv.DictReader(fp))
 end,cb=np.array([(float(r['frame_offset'])+float(r['frames']),float(r['host_callback_perf_counter_s'])) for r in rows]).T
 good=np.isfinite(end)&np.isfinite(cb)
 sr,regions,_=clock_regions(end[good],cb[good])
 assert sr==44100
 with wave.open(str(a.parent/meta['full_audio'])) as f:
  assert f.getsampwidth()==2 and f.getframerate()==48000
  pcm=np.frombuffer(f.readframes(f.getnframes()),'<i2')[::f.getnchannels()]
 n=4410
 x=np.lib.stride_tricks.sliding_window_view(pcm,n)[::882].astype(float)
 x-=x.mean(1,keepdims=True)
 power=(x*x).mean(1)
 host,_=map_receptive_centers(np.arange(len(x))*882+2204.5,2204.5,regions)
 vals=np.full((len(x),18),np.nan)
 freq=np.fft.rfftfreq(16384,1/sr)
 edges=np.linspace(50,490,17)
 noise=np.quantile(power,.2)
 for start in range(0,len(x),64):
  y=x[start:start+64]
  spec=abs(np.fft.rfft(y*np.hanning(n),16384))**2
  bands=np.log(np.maximum(1,np.stack([spec[:,(freq>=lo)&(freq<hi)].sum(1) for lo,hi in zip(edges,edges[1:])],1)))
  ac=np.fft.irfft(spec)[:,:885]
  ac/=np.maximum(ac[:,:1],1e-8)
  for k,row in enumerate(ac):
   r=start+k
   if power[r]<4*noise:continue
   peaks=np.where((row[89:883]>row[88:882])&(row[89:883]>=row[90:884]))[0]+89
   if not len(peaks):continue
   lag=peaks[row[peaks]>=.9*row[peaks].max()][0]
   if row[lag]<.45:continue
   pitch=sr/lag
   vals[r,:2]=np.log2(pitch)*12,row[lag]
   vals[r,2:]=bands[k]-bands[k].mean()
 for h in np.where((u[idx]==i)&(w[idx]==j))[0]:
  assert h not in seen
  seen.add(h)
  pos=host-t[idx[h]]
  use=(pos>=.05)&(pos<2.95)
  v=use&np.isfinite(vals[:,0])
  if v.sum()<3:continue
  a1=vals[v]
  cents=a1[:,0]-np.median(a1[:,0]); folded=(cents+6)%12-6
  s1=a1[a1[:,1]>=.65,0]
  Y[h]=np.r_[np.median(a1[:,0]),np.ptp(np.quantile(a1[:,0],[.25,.75])),np.median(a1[:,1]),v.sum()/use.sum(),10*np.log10(np.median(power[v])/32768**2),np.median(np.std(a1[:,2:],axis=0)),np.median(a1[:,2:],axis=0),np.ptp(np.quantile(folded,[.25,.75])),np.mean(abs(cents)>6),np.ptp(np.quantile(s1,[.25,.75])) if len(s1)>=3 else np.nan]
assert len(seen)==844
print(len(seen),np.isfinite(Y).all(1).sum())
np.savez_compressed(Path(__file__).with_name('robust62.npz'),idx=idx,Y=Y)
