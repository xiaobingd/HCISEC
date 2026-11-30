"""Strict original-window ACC-only R5 feature extraction and locked enrollment study inputs."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal,fft
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/audio_predictability_gated_residual_20261130'))
from context import SOURCE,CACHE,OPT,FOLDS,sha
import ast
_source=ROOT/'experiments/audio_crossfit_acoustic_audit_20261130/extract_acoustics.py'
_text=_source.read_text(encoding='utf-8').replace('best=float(segment[peaks].max());lag=int(peaks[segment[peaks]>=.9*best][0]+32)','best=float(segment[peaks].max());eligible=peaks[segment[peaks]>=.9*best];lag=int((eligible[0] if len(eligible) else peaks[np.argmax(segment[peaks])])+32)')
_tree=ast.parse(_text)
exec(compile(ast.Module(body=[n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name in ['frame_features','summarize']],type_ignores=[]),str(_source),'exec'))
OUT=ROOT/'outputs/vr261201_audio_enrollment_template_bias'
PRIVATE=ROOT/'outputs/vr261119_10x40_raw_acc/enrollment_template_bias_20261201'
def main():
 OUT.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(parents=True,exist_ok=True)
 spec=dict(plan_commit='e4b942b2260427076ebe746297783e01d2dd807a',data_sha256=sha(SOURCE/'acc_private.npz'),Audio_cache_sha256=sha(CACHE/'acoustic_features_private.npz'),fit_words=OPT,folds=FOLDS,seed=42,
  R5='originalfixed3sec hardwareACCgrid1000Hz;rawaxismax50..490power,tiesXYZ;100ms20mshop;16kresampling solelyreuseACF50..500Hz;7periodicityfeatures plus16band50..490Hz total3axispowercenteredlogratio median/IQR32 overvoicedframes;>=3voicedframes;period>=.45 andframeRMS>=20thpercentile+6dB',
  stage_A='30leaveidentitycorrectorspaces;9users8words;2000balancedepisodes;S2wordsx2windows,Tremaining6words;batch32,500steps;MLP232->64GELU->32GELU,wordbalancedpool,concattemplate192->64GELU->192;deltaNorm<=.25;loss1-cos+.05deltaSq;AdamWlr.0003wd.01clip1',
  gate='R2templateerrrelativeimprovement>=.05overR0/R1/R3/R5;>=6usersbetterthanR1;R4reported',query_Audio_reads=0,formal_query_scores_read=0)
 p=OUT/'protocol_public.json'
 if p.exists():assert json.loads(p.read_text())==spec
 else:p.write_text(json.dumps(spec,indent=2),encoding='utf-8')
 with np.load(SOURCE/'acc_private.npz') as archive:d={k:archive[k] for k in ['acc','user','word','starts']}
 fit=np.flatnonzero(np.isin(d['word'],OPT));inv=np.full(len(d['user']),-1);inv[fit]=np.arange(len(fit));features=np.full((len(fit),39),np.nan);quality=np.zeros(len(fit),bool);counts=np.zeros(len(fit),int);hashes=[]
 records=json.loads((SOURCE/'recordings_private.json').read_text(encoding='utf-8'));records=[r for r in records if r['word'] in OPT]
 for k,rec in enumerate(records):
  stem=Path(rec['stem']);path=stem.with_name(stem.name+'_full_imu.csv');r=pd.read_csv(path);latest=r.groupby('host_read_perf_counter_s').imu_sample_time.max();shift=np.median(latest.index.to_numpy()-latest.to_numpy());r=r[r.offscale_flags==0].drop_duplicates('imu_sample_time').sort_values('imu_sample_time');tt=r.imu_sample_time.to_numpy()+shift;acc=r[['accel_x','accel_y','accel_z']].to_numpy();hashes.append(sha(path))
  for j in np.flatnonzero((d['user']==rec['user'])&(d['word']==rec['word'])):
   grid=d['starts'][j]+np.arange(3000)/1000;wave=np.stack([np.interp(grid,tt,axis) for axis in acc.T]);power=np.exp(d['acc'][j].reshape(3,49,146).astype('float64'));axis=int(power[:,4:,:].sum((1,2)).argmax());ww=signal.resample_poly(wave[axis],16,1).astype('float32');centers,f0,voiced,clr,period=frame_features(ww);assert len(voiced)==146
   _,ok,n=summarize(f0,voiced,clr,period,np.ones(len(voiced),bool));index=inv[j];counts[index]=n
   if not ok:continue
   fr=np.arange(10,491,10);edges=np.linspace(50,490,17);total=power.sum(0);bands=np.stack([total[(fr>=a)&(fr<b)].sum(0) for a,b in zip(edges[:-1],edges[1:])],1);ratio=np.log(np.maximum(bands/np.maximum(bands.sum(1,keepdims=True),1e-20),1e-8));ratio-=ratio.mean(1,keepdims=True);summary,_,_=summarize(f0,voiced,ratio,period,np.ones(len(voiced),bool));features[index]=summary;quality[index]=True
  if (k+1)%10==0:print('R5_RAW_RECORDS',k+1,120,flush=True)
 np.savez_compressed(PRIVATE/'ACC_statistics_private.npz',indices=fit,features=features,valid=quality,voiced_frame_counts=counts)
 report=dict(status='PASS',raw_ACC_records=120,Audio_files_opened=0,windows=len(fit),valid_R5_windows=int(quality.sum()),all_ACC_windows_retained=True,cache_sha256=sha(PRIVATE/'ACC_statistics_private.npz'),source_record_sha256=hashes,physical_sync_claimed=False)
 (OUT/'input_audit_public.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('R5_PREPARATION_COMPLETE',int(quality.sum()),flush=True)
if __name__=='__main__':main()
