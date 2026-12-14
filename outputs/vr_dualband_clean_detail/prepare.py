from pathlib import Path
import sys,numpy as np,torch
from scipy import signal,ndimage
r=Path(sys.argv[1])
d=torch.load(r/'work/vr_personal_cross_full/cross_inputs.pt',map_location='cpu',weights_only=True)
low=[]
for folder in ('vr_esmb_alignment_recut','vr_esmb_alignment_recut_u02'):
    data=np.load(r/'work'/folder/'recut_private.npz')
    lookup={i[3:]:j for j,i in enumerate(data['sample_id'])}
    x=data['acc'][[lookup[i[3:]] for i in d['ids']],:,90:710]
    f,t,z=signal.stft(x-x.mean(-1,keepdims=True),1000,nperseg=128,noverlap=118,nfft=512)
    db=20*np.log10(np.maximum(abs(z[:,:,(f>=0)&(f<=400)]),1e-8))
    low.append(ndimage.zoom(db,(1,1,80/db.shape[-2],80/db.shape[-1]),order=1))
low=np.stack(low)
lo,hi=np.quantile(low[:,d['train'].numpy()],[.01,.99])
low=torch.tensor(np.clip(2*(low-lo)/(hi-lo)-1,-1,1),dtype=torch.float32)
d['x']=low
torch.save(d,r/'work/vr_dualband_clean_detail/clean_detail_inputs.pt')
print('Matched input shape',d['x'].shape,flush=True)

