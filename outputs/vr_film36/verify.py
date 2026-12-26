from pathlib import Path
import sys,base64,zlib,numpy as np
root=Path(sys.argv[1])
out=root/'work/vr_film36'
cache=root/'work/vr_seen_cross_a0a6'
d=np.load(root/'outputs/vr261119_10x40_raw_acc/hierarchical_phonetic/acc_private.npz')
r=np.load(cache/'reference_embeddings_private.npz')
a=np.load(out/'private.npz')
ix=a['indices']
assert np.array_equal(r['indices'],ix)
for key in ('user','word','ordinal','acc'):
    assert np.array_equal(d[key][ix],np.load(cache/(key+'.npy'),mmap_mode='r')[ix])
assert len(set(zip(*(d[k][ix] for k in ('user','word','ordinal')))))==len(ix)
v=a['features'].astype('<f4')
for fold in range(3):
    train=np.load(cache/f'normalization_fold{fold}_private.npz')['fit_indices']
    valid=np.isfinite(v).all(1)&np.isin(ix,train)
    u,w=d['user'][ix],d['word'][ix]
    cells=[sum(valid&(u==i)&(w==j)) for i in range(1,11) for j in np.unique(w[valid])]
    assert len(cells)==80 and min(cells)>0
    print(fold,sum(valid),min(cells),max(cells))
(out/'film36.b64').write_bytes(base64.b64encode(zlib.compress(v.tobytes())))