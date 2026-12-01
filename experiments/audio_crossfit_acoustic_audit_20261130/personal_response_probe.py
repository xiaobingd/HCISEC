"""Training-pool oracle diagnostic: does a speaker's audio-to-vibration slope transfer across words?"""
import json
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from segment_correspondence import CACHE,OUT,acc_segments
from study import SOURCE,FOLDS
def main():
    with np.load(CACHE/'segments_private.npz') as cache,np.load(SOURCE/'acc_private.npz') as d:
        y=cache['targets'];ii=cache['indices'];u=d['user'][ii];w=d['word'][ii]
        x=acc_segments(d,ii)[:,:,:147].reshape(len(ii),4,3,7,7).mean(-1).reshape(len(ii),4,21)
    good=np.isfinite(y).all((1,2));x=x-x.mean(1,keepdims=True);y=y-y.mean(1,keepdims=True)
    perm=np.arange(len(ii))
    for uid in range(1,11):
        for word in np.unique(w):
            js=np.flatnonzero(good&(u==uid)&(w==word))
            if len(js)<2:good[js]=False
            else:perm[js]=np.roll(js,1)
    rows=[]
    for f,held in enumerate(FOLDS):
        tr=good&~np.isin(w,held);q=good&np.isin(w,held)
        a=y/y[tr].std((0,1)).clip(1e-6);v=x/x[tr].std((0,1)).clip(1e-6)
        for arm,inpt in [('paired',a),('wrong_window',a[perm])]:
            def fit(mask):
                return Ridge(alpha=60,fit_intercept=False).fit(inpt[mask].reshape(-1,18),v[mask].reshape(-1,21))
            shared=fit(tr)
            local=[fit(tr&(u==uid)) for uid in range(1,11)]
            def mse(net):
                pred=net.predict(a[q].reshape(-1,18)).reshape(-1,4,21)
                return ((pred-v[q])**2).mean((1,2))
            s=np.stack([mse(net) for net in local],1);base=mse(shared)
            for uid in range(1,11):
                hit=u[q]==uid;other=np.delete(s[hit],uid-1,axis=1)
                rows.append(dict(arm=arm,user=uid,fold=f,shared=float(base[hit].mean()),own=float(s[hit,uid-1].mean()),other=float(other.mean()),rank1=float((s[hit].argmin(1)==uid-1).mean())))
    result=dict(protocol='offline measured paired Audio+ACC needed at probe; 8 train/4 held words; regress within-window centered 18 acoustic values to 21 ACC band powers, no intercept; identity-specific/shared/same-user same-word wrong-window controls; not deployed authentication',per_user_fold=rows)
    for arm in ['paired','wrong_window']:
        group=[r for r in rows if r['arm']==arm];result[arm]={k:float(np.mean([r[k] for r in group])) for k in ['shared','own','other','rank1']}
    (OUT/'personal_probe_public.json').write_text(json.dumps(result,separators=(',',':')))
    print(result['paired'],result['wrong_window'])
if __name__=='__main__':
    with threadpool_limits(4):main()
