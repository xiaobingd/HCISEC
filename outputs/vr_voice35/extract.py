import numpy as np,sys,json
from pathlib import Path
root=Path(sys.argv[1])
out=root/'work/vr_voice35'
sys.path[:0]=[str(out/'deps'),str(root/'work/public_signal_runtime_20261028'),str(root/'experiments/audio_phonetic_cross_content_20261127')]
import parselmouth as pm
from parselmouth.praat import call
from clock_mapping import clock_regions
d=root/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic'
words=[0,10,7,13,15,4,6,2,5,14,1,11]
D=np.load(d/'acc_private.npz')
u,w,t=[D[k] for k in ('user','word','starts')]
feat=np.full((len(t),7),np.nan)
for n,o in enumerate([o for o in json.loads((d/'recordings_private.json').read_text(encoding='utf8')) if o['word'] in words]):
 i,j=o['user'],o['word']
 stem=Path(o['stem'])
 meta=json.loads(Path(str(stem)+'_meta.json').read_text(encoding='utf-8-sig'))
 snd=pm.Sound(str(stem.parent/meta['full_audio']))
 assert snd.sampling_frequency==48000
 a=np.load(d/'teacher_records'/f'u{i:02}_w{j:02}_private.npz')
 _,segments,_=clock_regions(a['clock_frame_end'],a['clock_host'])
 for k in np.where((u==i)&(w==j))[0]:
    spans=[]
    for b in segments:
        l,h=(np.array([t[k],t[k]+3])-b['intercept'])/b['slope']
        spans.append((max(l,b['pcm_start']),min(h,b['pcm_end'],snd.n_samples)))
    if not spans:continue
    l,h=map(int,max(spans,key=lambda p:p[1]-p[0]))
    if h-l<48000:continue
    x=snd.values[0,l:h]
    y=pm.Sound(x,48000)
    pitch=y.to_pitch(.02,65,450)
    pp=call([y,pitch],'To PointProcess (cc)')
    arg=[0,0,1/450,1/65,1.3]
    jitter=call(pp,'Get jitter (local)',*arg)
    shimmer=call([y,pp],'Get shimmer (local)',*arg,1.6)
    hnr=call(y.to_harmonicity_cc(.02,65),'Get mean',0,0)
    f=pitch.selected_array['frequency']
    c=np.rint(pitch.xs()*48000).astype(int)
    ok=(f>0)&(c>=2400)&(c+2400<=len(x))
    if ok.sum()<5:continue
    z=x[c[ok,None]+np.arange(-2400,2400)]*np.hanning(4800)
    p=20*np.log10(np.abs(np.fft.rfft(z,8192))+1e-10)
    harm=np.arange(1,7)
    bins=np.rint(f[ok,None]*harm*8192/48000).astype(int)
    db=np.stack([p[np.arange(len(p))[:,None],bins+off] for off in (-1,0,1)]).max(0)
    slope=np.polyfit(np.log2(harm),db.T,1)[0]
    feat[k]=[jitter,shimmer,hnr,np.median(db[:,0]-db[:,1]),np.median(slope),np.log(np.median(f[ok])),ok.mean()]
 if n%10==9:print(n+1,np.isfinite(feat).all(1).sum(),flush=True)
assert n==119
ix=np.flatnonzero(np.isin(w,words))
np.savez(out/'private.npz',features=feat[ix],indices=ix)
