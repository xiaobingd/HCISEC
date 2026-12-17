import torch,sys,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path('/root/vr_fullband_resume_42522')
sys.path.insert(0,str(root))
from train_detail_ten import Forward2D,GeneratorAudioToAcc
def read(p):return torch.load(p,map_location='cpu',weights_only=True)
d=read(root/'clean_detail_inputs.pt')
ids=np.where(~d['train'].numpy())[0]
x,y=d['x'][0,ids],d['y'][0,ids]
cols=[0,2,4]
print([d['ids'][ids[k]] for k in cols])
fig,axes=plt.subplots(6,3,figsize=(12,12),layout='constrained')
spectra=[y[:,0],None,None,x[:,2],None,None]
for j,name in enumerate(['deconv','resize']):
    g=Forward2D().eval()
    f=GeneratorAudioToAcc(1,64,3,upsample=name).eval()
    sg,sf=read('grid_pairrank_'+name+'_300.pt')
    g.load_state_dict(sg);f.load_state_dict(sf)
    with torch.no_grad():
        p=g(x);c=f(p)
    spectra[j+1]=p[:,0];spectra[j+4]=c[:,2]
    print(name,len(x),float((p-y).abs().mean()),float((c-x).abs().mean()),float((p.diff(dim=-1)-y.diff(dim=-1)).abs().mean()))
for i,row in enumerate(spectra):
    for col,k in enumerate(cols):
        ax=axes[i,col]
        im=ax.imshow(row[k],origin='lower',cmap='magma',interpolation='nearest',aspect='auto',vmin=-1,vmax=1,extent=[0,.62,0,8 if i<3 else 400])
        if i==0:ax.set_title(['W001   zero','W002   one','W003   two'][col]+'   /   rep 4')
        if i<5:ax.set_xticks([])
        else:ax.set_xlabel('Time (s)')
        if not col:ax.set_ylabel(['Real Audio','Deconv 300','Resize 300','Real ACC Z','Deconv cycle','Resize cycle'][i]+('\n(kHz)' if i<3 else '\n(Hz)'))
fig.suptitle('U01   /   Identity-selective CycleGAN: decoder comparison   /   Held-out repetitions',fontsize=15)
fig.colorbar(im,ax=axes,shrink=.55,label='Normalized log magnitude')
fig.savefig('grid_private.png',dpi=145)
