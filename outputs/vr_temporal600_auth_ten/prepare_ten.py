import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path(sys.argv[1])
work = root/'work/vr_temporal600_auth_ten'
recut = (root/'work/vr_esmb_alignment_recut_u02/recut.py').read_text(encoding='utf-8-sig')
cut = recut[recut.index('groups={}'):recut.index("        old_fs,old_pcm=wavfile.read")] + "        acc.append(x); audio.append(y); ids.append(r['sample_id']); starts.append(start)\n"

cut = cut.replace("np.genfromtxt(source('_full_imu.csv'),delimiter=',',names=True)", "pd.read_csv(source('_full_imu.csv'), float_precision='round_trip').to_records(index=False)").replace("np.genfromtxt(source('_audio_timestamps.csv'),delimiter=',',names=True)", "pd.read_csv(source('_audio_timestamps.csv'), float_precision='round_trip').to_records(index=False)").replace("wavfile.read(source('_full_audio.wav'))", "wavfile.read(source('_full_audio.wav'), mmap=True)")
header = recut[:recut.index("root=Path")]
helpers = recut[recut.index('def env'):recut.index('a=env(')] + recut[recut.index('def cor'):recut.index('lag=max')]
auth = (root/'work/vr_temporal600_auth/evaluate.py').read_text(encoding='utf-8-sig')
scope = {'__name__':'__main__'}
exec(auth[:auth.index('class Forward')], scope)
lo,hi = scope['lo'],scope['hi']
x_spec = scope['spec']
src = (root/'work/vr_esmb_fullband_audio_200epoch/train.py').read_text(encoding='utf-8-sig')
fn = src[src.index('    def audio_spec'):src.index('    ys=np.stack')]
from textwrap import dedent
exec(dedent(fn), scope)
audio_spec = scope['audio_spec']

old = torch.load(root/'work/vr_personal_cross_full/cross_inputs.pt',map_location='cpu',weights_only=True)
held = old['train'].numpy()
training_keys = [k[3:] for k,keep in zip(old['ids'],held) if keep]
original_audio=[]
for folder in ('vr_esmb_alignment_recut','vr_esmb_alignment_recut_u02'):
    with np.load(root/'work'/folder/'recut_private.npz') as data:
        lookup={s[3:]:i for i,s in enumerate(data['sample_id'])}
        lag=int(data['lag_ms'])*16
        original_audio.extend(audio_spec(data['audio'][lookup[k],1440+lag:11360+lag]) for k in training_keys)
alo,ahi = np.quantile(np.stack(original_audio), [.01,.99])
manifest = root/'outputs/vr261119_10x40_raw_acc/mapping_44100/consistent_timebase/aligned_manifest_private.json'
all_rows = json.loads(manifest.read_text(encoding='utf-8'))['records']
summary={}
for owner in range(3,11):
    rows = [row for row in all_rows if row['sample_id'].startswith(f'{owner:02}_') and int(row['sample_id'].split('_')[-1])<3]
    assert len(rows)==120 and all(int(row['sample_id'].split('_')[-1])<3 for row in rows)
    ns={'rows':rows, 'pd':pd}
    exec(header+cut+helpers, ns)
    ns['fields']=np.array([list(map(int,s.split('_'))) for s in ns['ids']])
    acc,audio=np.asarray(ns['acc']),np.asarray(ns['audio'])
    a=ns['env'](acc,1000)
    b=ns['env'](audio,16000)
    ns['a']=a
    train=np.ones(len(a),dtype=bool)
    lag=max(range(-10,11),key=lambda z:(lambda d:d['correct']-d['wrong_repeat'])(ns['compare'](b,z,train)))
    x=np.stack([x_spec(v[:,90:710]) for v in acc])
    y=np.stack([audio_spec(v[1440+160*lag:11360+160*lag]) for v in audio])
    def scale(z,l,h):
        return torch.tensor(np.clip(2*(z-l)/(h-l)-1,-1,1),dtype=torch.float32)
    torch.save({'x':scale(x,lo,hi),'y':scale(y,alo,ahi)}, work/f'enroll_u{owner}.pt')
    summary[f'U{owner:02}']={'paired_registrations':len(a),'lag_ms':10*lag}
    print(f'U{owner:02} prepared {len(a)} registration pairs',flush=True)
(work/'preparation_public.json').write_text(json.dumps(summary,indent=2))




