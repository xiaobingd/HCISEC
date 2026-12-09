from collections import defaultdict
import json
from pathlib import Path
import wave
import numpy as np
import pandas as pd

ROOT=Path(r'D:\Codex\HCISEC')
DATA=ROOT/'outputs/vr261119_10x40_raw_acc'
OUT=ROOT/'outputs/vr261209_relative_response'
groups=defaultdict(list)
for row in json.loads((DATA/'phrase_auth/source_manifest_private.json').read_text(encoding='gb18030')):
    if int(row['sample_id'].split('_')[-1])<3:
        clip=Path(row['audio_file'])
        groups[clip.parent.parent/row['record_group']].append(clip)
hits={44100:0,48000:0}
shifts=[]
equivalent=[]
for stem,clips in groups.items():
    meta=json.loads(stem.with_name(stem.name+'_meta.json').read_text(encoding='utf-8-sig'))
    by_name={Path(r['audio_file']).name:r for r in meta['segments']}
    callback=pd.read_csv(stem.with_name(stem.name+'_audio_timestamps.csv'))
    frames=(callback.frame_offset+callback.frames).to_numpy()
    host=callback.host_callback_perf_counter_s.to_numpy()
    with wave.open(str(stem.parent/meta['full_audio'])) as full:
        for clip in clips:
            with wave.open(str(clip)) as part:
                n=part.getnframes()
                recorded=part.readframes(n)
            s=by_name[clip.name]
            bounds=np.array([s['start_audio_s'],s['end_audio_s']])
            original=np.interp(bounds,frames/48000,host)
            wrong=np.interp(bounds,frames/44100,host)
            consistent=np.interp(bounds*48000/44100,frames/44100,host)
            shifts.append(1000*(wrong-original))
            equivalent.append(1000*np.max(abs(consistent-original)))
            for rate in hits:
                start=bounds[0]*rate
                for pos in sorted({int(start),round(start),int(np.ceil(start))}):
                    if 0<=pos<=full.getnframes()-n:
                        full.setpos(pos)
                        if full.readframes(n)==recorded:
                            hits[rate]+=1
                            break
x=np.asarray(shifts)
result=dict(groups=len(groups),registration_windows=len(x),evaluation_audio_reads=0,
    exact_pcm_slice_matches=hits,unscaled_44100_boundary_ms={
        key:dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()))
        for key,a in zip(('start','end','center'),(x[:,0],x[:,1],x.mean(1)))},
    frame_preserving_max_difference_ms=float(max(equivalent)))
(OUT/'timebase_replay_public.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(result,flush=True)

