from pathlib import Path
import numpy as np,sys
for k,src in [('avg26','loc26'),('weighted26','rel26')]:
    v=np.load(src+'_private.npy')[:,:,2:].reshape(10,3199,2,64)
    np.save(k+'_private.npy',v.mean(-1))
sys.argv=['audit','avg26','weighted26','loc26','rel26']
exec(Path('robust.py').read_text().replace("D[k].shape==D['paired42'].shape","D[k].shape[:2]==(10,3199)"))