import json,numpy as np,sys
from pathlib import Path
p=Path(sys.argv[1])
d=p/'outputs/vr261119_10x40_raw_acc'
a=np.load(d/'hierarchical_phonetic/acc_private.npz')
assert np.array_equal(a['acc'],np.load(p/'work/vr_seen_cross_a0a6/acc.npy'))
records=json.loads((d/'hierarchical_phonetic/recordings_private.json').read_text(encoding='utf8'))
from collections import Counter
rows=json.loads((d/'mapping_44100/consistent_timebase/aligned_manifest_private.json').read_text(encoding='utf8'))['records']
stems={(int(o['user']),int(o['word'])):Path(o['stem']).name for o in records}
C={}
for i in range(1,11):
 b=np.load(p/f'work/vr_t8_repeat48000/private{i}.npz')
 for j,k in zip(b['w'],b['r']):C[i,j,k]=None
for o in rows:
 i,j,k=map(int,o['sample_id'].split('_'))
 assert Path(o['record_group']).name==stems[i,j]
 if (i,j,k) in C:C[i,j,k]=np.mean(o['imu_interval'])
assert len(C)==3199 and None not in C.values()
acc=a["acc"]
cnt=[];covered=[];quality=[]
for i,j in stems:
 c=np.array([v for (ii,jj,k),v in C.items() if ii==i and jj==j])
 for t in np.where((a['user']==i)&(a['word']==j))[0]:
    s=a['starts'][t]
    cnt.append(int(((c>=s)&(c<s+3)).sum()))
    covered.append(int(((c>=s+.31)&(c<=s+2.69)).sum()))
    z=np.exp(acc[t].reshape(3,49,146))[:,9:40].mean((0,1))
    r=np.convolve(z,np.ones(27),'valid')
    quality.append([10*np.log10(z.max()/np.median(z)),r[60]/z.sum(),r.max()/z.sum()])
print(len(stems),Counter(cnt),sum(cnt),sum(covered),np.median(quality,0))
