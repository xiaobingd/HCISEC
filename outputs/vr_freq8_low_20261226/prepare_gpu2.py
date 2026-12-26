from pathlib import Path
for k in [1,2]:
 p=Path(f'matched_low_k{k}/extract.py')
 s=p.read_text().replace('Path(__file__).resolve().parent','Path.cwd()').replace('T=torch.from_numpy(x)','T=torch.from_numpy(x).to(device)').replace('if device=="cpu":batch=', 'batch=')
 for i in range(1,11):
    import numpy as np
    a=np.load(f'../vr_t8_repeat48000/inputs48000/private{i}.npz')
    b=np.load(p.parent/f'private{i}.npz')
    ix=a['ix']
    keep=sorted(j for w in range(40) for j in sorted(np.flatnonzero(a['w'][ix]==w),key=lambda j:a['r'][ix[j]])[:k])
    assert np.array_equal(b['x'],a['x'][ix[keep]]) and np.array_equal(b['y'],a['y'][keep])
 s=s.replace('out.parent/',"Path('../../vr_t8_repeat48000/inputs48000')/")
 p.with_name('score_gpu.py').write_text(p.with_name('score.py').read_text().replace('../private','../../vr_t8_repeat48000/inputs48000/private'))
 p.with_name('extract_gpu.py').write_text(s)
p=Path('gpu_low.sh')
Path('gpu_fix.sh').write_text(p.read_text().replace('extract.py','extract_gpu.py').replace('score.py','score_gpu.py'))