exec(open('evaluate.py').read().split('chunks=[]')[0])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
s=torch.load('T8_1.pt',map_location='cpu',weights_only=True)
g=Forward2D().eval()
f=GeneratorAudioToAcc(1,64,3,upsample='resize').eval()
g.load_state_dict(s['g'])
f.load_state_dict(s['f'])
lo,hi=s['bounds'].tolist()
def read(i,reg=False):
 d=np.load(f'private{i}.npz')
 mask=(d['w']==0)&((d['r']<3) if reg else (d['r']==5))
 return torch.tensor(d['x'][mask]).float()/127.5-1
a=torch.cat([read(1,True),read(1),read(2)])
assert len(a)==5
with torch.no_grad():
 y=g((2*(a-lo)/(hi-lo)-1).clamp(-1,1))
 c=(f(y)+1)*.5*(hi-lo)+lo
ref=y[:3].mean(0)
fig,axes=plt.subplots(4,3,figsize=(12,8),layout='constrained')
for j,k in enumerate([slice(0,3),3,4]):
 def pick(z):return z[k].mean(0) if j==0 else z[k]
 for i,(z,title,lim) in enumerate([(pick(a)[2],'Input ACC Z',400),(pick(y)[0],'Generated Audio',8000),(pick(c)[2],'Cycle ACC Z',400),((pick(y)-ref).abs()[0],'Audio template error',8000)]):
  ax=axes[i,j]
  im=ax.imshow(z,origin='lower',aspect='auto',interpolation='nearest',extent=[0,620,0,lim],cmap='magma' if i<3 else 'viridis',vmin=-1 if i<3 else 0,vmax=1 if i<3 else .6)
  if not j:ax.set_ylabel(title+' (Hz)')
  if i==0:ax.set_title(['U01 enrollment mean (1-3)','U01 genuine (6)','U02 impostor (6)'][j])
  if i==3:ax.set_xlabel('Time (ms)')
  if j==2:fig.colorbar(im,ax=ax,pad=.02)

fig.suptitle('Personal T8   /   U01 model   /   W001   /   300 updates',fontsize=16)
fig.savefig('t8_preview_private.png',dpi=145)
