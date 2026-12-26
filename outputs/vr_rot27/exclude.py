from pathlib import Path
import numpy as np
from joint import data
from sklearn.metrics import roc_auc_score
for K in (1,2,3):
    x,w,r,u,fit,Y=data(K)
    scores=np.load(Path(f'k{K}')/'matrix.npy')
    for j in range(2):
        for i in range(10):
            gaps=[]
            for k in range(10):
                if k==i:continue
                q=(r>=5)&(u!=k+1)
                def auc(model):return roc_auc_score(u[q]==i+1,scores[model,i,q,j])
                gaps.append(auc(i)-auc(k))
            print("G",K,j,i,round(100*np.mean(gaps),5))
