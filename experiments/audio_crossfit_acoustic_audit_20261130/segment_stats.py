import numpy as np

def acc_segments(data,indices):
    x=data['acc'][indices];v=data['valid'][indices];parts=[]
    for ix in np.array_split(np.arange(x.shape[-1]),4):
        mask=v[:,ix];n=mask.sum(1).clip(1);h=x[:,:,ix]
        mean=(h*mask[:,None]).sum(-1)/n[:,None]
        std=np.sqrt((((h-mean[:,:,None])**2)*mask[:,None]).sum(-1)/n[:,None]+1e-8)
        parts.append(np.concatenate([mean,std],1))
    return np.stack(parts,1)


