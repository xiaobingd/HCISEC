import json,sys,collections
from pathlib import Path
rows=json.loads((Path(sys.argv[1])/'outputs/vr261119_10x40_raw_acc/mapping_44100/consistent_timebase/aligned_manifest_private.json').read_text(encoding='utf8'))['records']
groups=collections.defaultdict(list)
for d in rows:
    t=sum(d['imu_interval'])/2
    r=int(d['sample_id'].split('_')[-1])
    groups[d['record_group']].append((t,0 if r<3 else 1 if r<5 else 2))
gaps=[(b-a,i,j) for g in groups.values() for n,(a,i) in enumerate(sorted(g)) for b,j in sorted(g)[n+1:]]
print(len(rows),len(groups),sum(bool(d['physical_sync_verified']) for d in rows))
print(min(x for x,i,j in gaps if i!=j),collections.Counter((i,j) for x,i,j in gaps if x<.62))
