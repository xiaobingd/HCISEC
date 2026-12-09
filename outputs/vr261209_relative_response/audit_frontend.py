import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile

ROOT=Path(r'D:\Codex\HCISEC')
MANIFEST=ROOT/'outputs/vr261119_10x40_raw_acc/phrase_auth/source_manifest_private.json'
OUT=ROOT/'outputs/vr261209_relative_response'

def summarize(x):
    return dict(min=float(np.min(x)),median=float(np.median(x)),max=float(np.max(x)))

def main():
    rows=json.loads(MANIFEST.read_text(encoding='gb18030'))
    groups=defaultdict(list)
    counts=Counter()
    for row in rows:
        u,w,k=map(int,row['sample_id'].split('_'))
        if k>=3:
            continue
        pcm=Path(row['audio_file'])
        groups[pcm.parent.parent/row['record_group']].append(row)
        counts[u,w]+=1
    assert len(rows)==len({r['sample_id'] for r in rows})==3200
    assert len(counts)==400 and set(counts.values())=={3}
    rates, imu95, gaps, clock, durations=[],[],[],[],[]
    meta_audio, meta_imu=set(),set()
    invalid=Counter()
    for stem,members in groups.items():
        def file(suffix):
            return stem.with_name(stem.name+suffix)
        meta=json.loads(file('_meta.json').read_text(encoding='utf-8-sig'))
        meta_audio.update(meta['audio'])
        meta_imu.update(meta['imu'])
        raw=pd.read_csv(file('_full_imu.csv'))
        cb=pd.read_csv(file('_audio_timestamps.csv'))
        clean=raw[(raw.offscale_flags==0)].drop_duplicates('imu_sample_time').sort_values('imu_sample_time')
        t=clean.imu_sample_time.to_numpy()
        latest=raw.groupby('host_read_perf_counter_s').imu_sample_time.max()
        lag=float(np.median(latest.index.to_numpy()-latest.to_numpy()))
        t=t+lag
        interval=np.diff(t)
        imu95.append(1/np.quantile(interval,.95))
        frame=(cb.frame_offset+cb.frames).to_numpy()
        host=cb.host_callback_perf_counter_s.to_numpy()
        slope,offset=np.polyfit(frame,host-host[0],1)
        rates.append(1/slope)
        clock.append(1000*np.quantile(np.abs(host-host[0]-(slope*frame+offset)),.95))
        seg={Path(q['audio_file']).name:q for q in meta['segments']}
        for member in members:
            a=Path(member['audio_file'])
            fs,x=wavfile.read(a)
            q=seg[a.name]
            lo,hi=np.interp([q['start_audio_s'],q['end_audio_s']],frame/48000,host)
            sub=t[np.searchsorted(t,lo):np.searchsorted(t,hi)]
            durations.append(len(x)/fs)
            if fs!=48000 or x.dtype!=np.int16: invalid['pcm_header']+=1
            if lo<t[0] or hi>t[-1]: invalid['imu_outside']+=1
            if len(sub)<100: invalid['short_imu']+=1
            if len(sub)>1: gaps.append(1000*np.diff(sub).max())
    # Timing support is distinct from an independently measured sensor frequency response.
    cap=.45*min(imu95)
    bands=[[b,b+30] for b in range(100,400,30) if b+30<=cap]
    val=dict(registration_windows=sum(counts.values()), users=10,words=40,
        capture_groups=len(groups),takes=[1,2,3],evaluation_audio_reads=0,
        audio_header_hz=48000, audio_host_fit_hz=summarize(rates),
        imu_effective_p95_hz=summarize(imu95),max_imu_gap_ms=summarize(gaps),
        host_callback_residual_p95_ms=summarize(clock),duration_s=summarize(durations),
        timing_supported_bands_hz=bands,invalid=dict(invalid),
        audio_metadata_keys=sorted(meta_audio),imu_metadata_keys=sorted(meta_imu),
        physical_sync_verified=False)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'frontend_audit_public.json').write_text(json.dumps(val,indent=2),encoding='utf8')
    print(json.dumps(val),flush=True)
if __name__=='__main__':
    main()

