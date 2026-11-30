"""Training-only physical Audio statistics in fixed IMU windows; no teacher token counts."""
import json,time,math
from pathlib import Path
import numpy as np
from scipy import signal,fft
from scipy.io import wavfile
from threadpoolctl import threadpool_limits
from study import SOURCE,PRIVATE,OUT,OPT,lock,sha
from clock_mapping import clock_regions,map_receptive_centers

def frame_features(wave):
 n=1600;hop=320;nfft=4096
 if len(wave)<n:return np.empty(0),np.empty(0),np.empty(0,dtype=bool),np.empty((0,16)),np.empty(0)
 frame=np.lib.stride_tricks.sliding_window_view(wave,n)[::hop].copy();frame-=frame.mean(1,keepdims=True)
 rms=np.sqrt(np.mean(frame**2,axis=1)+1e-20);db=20*np.log10(rms);hann=signal.windows.hann(n,sym=False).astype('float32')
 f=fft.rfft(frame*hann,n=nfft,axis=1,workers=1);power=abs(f)**2;acf=fft.irfft(power,n=nfft,axis=1,workers=1)[:,:n];acf/=np.maximum(acf[:,0:1],1e-20)
 f0=np.full(len(frame),np.nan,dtype='float32');period=np.zeros(len(frame),dtype='float32')
 for i,row in enumerate(acf):
  segment=row[32:321];peaks,_=signal.find_peaks(segment)
  if len(peaks):
   best=float(segment[peaks].max());lag=int(peaks[segment[peaks]>=.9*best][0]+32)
  else:lag=int(np.argmax(segment)+32)
  den=row[lag-1]-2*row[lag]+row[lag+1];delta=.5*(row[lag-1]-row[lag+1])/den if abs(den)>1e-12 else 0.;delta=float(np.clip(delta,-1,1))
  f0[i]=16000/(lag+delta);period[i]=row[lag]
 voiced=(period>=.45)&(db>=np.quantile(db,.2)+6)&(f0>=50)&(f0<=500)
 freq=fft.rfftfreq(nfft,1/16000);edges=np.linspace(50,490,17);bands=np.stack([power[:,(freq>=a)&(freq<b)].sum(1) for a,b in zip(edges[:-1],edges[1:])],1)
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

def run():
 lock();path=PRIVATE/'acoustic_features_private.npz'
 if path.exists() and (OUT/'acoustic_extraction_public.json').exists():
  report=json.loads((OUT/'acoustic_extraction_public.json').read_text(encoding='utf-8'));assert sha(path)==report['feature_cache_sha256'];print('ACOUSTIC_CACHE_REUSED',flush=True);return
 data=np.load(SOURCE/'acc_private.npz');fit=np.flatnonzero(np.isin(data['word'],OPT));reverse=np.full(len(data['user']),-1,dtype=int);reverse[fit]=np.arange(len(fit))
 features=np.full((len(fit),39),np.nan,dtype='float32');quality=np.zeros(len(fit),dtype=bool);counts=np.zeros(len(fit),dtype=int)
 records=json.loads((SOURCE/'recordings_private.json').read_text(encoding='utf-8'));records=[r for r in records if r['word'] in OPT];assert len(records)==120
 rows=[];began=time.perf_counter()
 for k,rec in enumerate(records):
  uid,word=int(rec['user']),int(rec['word']);stem=Path(rec['stem']);meta=json.loads(stem.with_name(stem.name+'_meta.json').read_text(encoding='utf-8-sig'))
  audio=stem.parent/meta['full_audio'];header,pcm=wavfile.read(audio);assert pcm.dtype==np.int16
  if pcm.ndim==2:pcm=pcm[:,0]
  with np.load(SOURCE/'teacher_records'/f'u{uid:02}_w{word:02}_private.npz') as cache:
   nominal,segments,_=clock_regions(cache['clock_frame_end'],cache['clock_host'])
  pcm=pcm.astype('float32')/32768;g=math.gcd(nominal,16000);wave=signal.resample_poly(pcm,16000//g,nominal//g).astype('float32')
  centers,f0,voiced,clr,period=frame_features(wave);host,regions=map_receptive_centers(centers*nominal,(1600-1)/2/16000*nominal,segments)
  ii=np.flatnonzero((data['user']==uid)&(data['word']==word));assert np.isin(ii,fit).all()
  for j in ii:
   # Mapping returns valid index intervals, not a per-frame region label; invalid hosts areNaN.
   start=float(data['starts'][j]);mask=np.isfinite(host)&(host>=start)&(host<start+3)
   feature,ok,n=summarize(f0,voiced,clr,period,mask);features[reverse[j]]=feature;quality[reverse[j]]=ok;counts[reverse[j]]=n
  rows.append(dict(user=uid,word=word,windows=len(ii),acoustic_valid_windows=int(quality[reverse[ii]].sum()),header_rate=int(header),actual_clock_nominal_rate=int(nominal),
   clockvalid_frames=int(np.isfinite(host).sum()),clockinvalid_frames=int((~np.isfinite(host)).sum()),source_sha256=sha(audio)))
  if (k+1)%10==0:print('RAW_ACOUSTICS',k+1,120,'seconds',round(time.perf_counter()-began,1),flush=True)
 assert len(rows)==120 and len({r['source_sha256'] for r in rows})==120
 np.savez_compressed(path,indices=fit,features=features,valid=quality,voiced_frame_counts=counts)
 report=dict(status='COMPLETE',rawAudio_records_read=120,allowed_words=OPT,forbidden_word_Audio_reads=0,query_Audio_reads=0,Audio_windows=len(fit),valid_windows=int(quality.sum()),
  invalid_windows=int((~quality).sum()),all_ACC_windows_retained=True,features_dimensions=dict(pitch=7,lowfreq=32,combined=39),
  absolute_amplitude_not_in_features=True,framewise_logratio_normalization=True,physical_sync_verified=False,
  feature_cache_sha256=sha(path),records=rows,elapsed_s=time.perf_counter()-began)
 (OUT/'acoustic_extraction_public.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('ACOUSTICS_COMPLETE',int(quality.sum()),len(fit),flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=1):run()
