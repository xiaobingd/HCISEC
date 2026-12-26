from net28 import *
import time
names=['simple','white','dual','anchor','full']
def measure(s):
    cut=np.nextafter(np.quantile(s[cal][u[cal,None]!=USERS],.95,method='higher'),np.inf)
    return [[m[k] for k in ['FAR','FRR','HTER','EER','AUC']] for i in range(10) for m in [independent_metrics(u[q]==i+1,s[q,i],cut)]]
def score(z,held):
    _,b,_,anchor=space(z[held],z,u[held],w[held])
    def cos(v):return v@unit(v[reg].mean((1,2))).T
    def dual(h):return np.column_stack([dual_column(b,reg[i],h[i]) for i in range(10)])
    return np.stack([cos(z),cos(b),dual(anchor*0),dual(anchor),dual(anchor)])
def emit(tag,arm,d):
    for k in range(len(d[0])):
        a=d[:,k]*100
        for j,v in enumerate(np.vstack([a.mean((0,1)),a.mean(1),a.mean(0)])):
            print('R',tag,arm,names[k],j,*v.round(4))
if __name__=='__main__':
    for arm in ['A0','A1','A2','A3','A4']:
        d=np.stack([np.load(f'../vr_seen_cross_a0a6/study28/{arm}_{seed}.npy') for seed in (42,43,44)])
        for j,tag in enumerate(['history','dev']):emit(tag,arm,d[:,:,j])
    for arm in ['old_id','old_audio','old_wrong','acc','id','audio','wrong']:
        result=[]
        for seed in (42,43,44):
            scores=[]
            for f in range(3):
                def read(key):
                    path=out/f'{key}_{seed}_{f}.npy'
                    while not path.exists():time.sleep(3)
                    return unit(np.load(path).astype(float))
                if arm.startswith('old'):
                    z=unit(np.load(f'k2/{arm[4:]}{seed}.npy').astype(float))
                else:
                    z=read('acc')
                    if arm!='acc':z=unit(np.c_[z,.5*read(arm)])
                scores.append(score(z,fit&np.isin(w,pool[f::7])))
            a=np.mean(scores,0)
            for j in [0,1,2,4]:
                a[j]-=np.stack([np.delete(a[j],i,1).max(1) for i in range(10)],1)
            result.append([measure(s) for s in a])
        emit('strict',arm,np.array(result))
