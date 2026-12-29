set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES=''
for n in 300 600 1200 3000; do
 if [ ! -s t8_steps52/c$n.pt ]; then
   for try in 1 2 3; do
     END_STEP=$n python -u pilot52.py >>t8_steps52/staged.log 2>&1 && break
     sleep 5
   done
   test -s t8_steps52/c$n.pt
 fi
 if [ ! -s t8_steps52/res$n.json ]; then python -u eval52.py $n; fi
 python - <<'PY'
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
p=Path('t8_steps52')
steps=[i for i in (300,600,1200,3000) if (p/f'grid{i}.npy').exists()]
fig,ax=plt.subplots(len(steps),6,squeeze=False,figsize=(17,len(steps)*2.6),layout='constrained')
for row,n in enumerate(steps):
 for j,x in enumerate(np.load(p/f'grid{n}.npy')):
  a=ax[row,j]
  im=a.imshow(x,origin='lower',aspect='auto',extent=[0,620,0,400 if j in (3,5) else 8000],cmap='magma',vmin=-1,vmax=1,interpolation='nearest')
  if not row:a.set_title(['Real Audio (reg 1)','Fake Audio (reg 1)','U01 fake (6)','U01 cycle Z (6)','U02 fake (6)','U02 cycle Z (6)'][j])
  if not j:a.set_ylabel(str(n)+' steps / Hz')
  if row==len(steps)-1:a.set_xlabel('ms')
fig.colorbar(im,ax=ax)
fig.savefig(p/'steps_private.png',dpi=130)
PY
done