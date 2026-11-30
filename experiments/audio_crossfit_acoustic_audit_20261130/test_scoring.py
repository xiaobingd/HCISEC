import numpy as np
from analyze import score_matrix,competitor,prepare

def run():
 rng=np.random.default_rng(42);prototype=rng.normal(size=(1,391)).astype('float32');prototype/=np.linalg.norm(prototype)
 query=rng.normal(size=(9,391)).astype('float32');proto=np.repeat(prototype,10,axis=0)
 s=score_matrix(query,proto);assert np.all(np.ptp(s,axis=1)==0) and np.array_equal(competitor(s),np.zeros_like(s))
 data=rng.normal(size=(12,7));fit=np.arange(8);a,stats=prepare(data,fit)
 changed=data.copy();changed[8:]+=1000;b,newstats=prepare(changed,fit)
 assert all(np.array_equal(stats[k],newstats[k]) for k in stats) and np.array_equal(a[:8],b[:8])
 print('PASS:identical dictionary templatesexactties;competitorzero;heldoutfeatures cannotchange preprocessing')

if __name__=='__main__':run()
