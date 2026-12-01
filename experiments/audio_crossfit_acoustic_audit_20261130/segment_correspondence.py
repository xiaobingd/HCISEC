"""Train-word-only measurement of within-recording acoustic correspondence."""
import json, math
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy import signal
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from extract_acoustics import frame_features,clock_regions,map_receptive_centers
from study import SOURCE,ROOT,OPT,FOLDS,sha

OUT=ROOT/'outputs/vr261202_segment_correspondence'
CACHE=ROOT/'outputs/vr261119_10x40_raw_acc/segment_correspondence'
GROUPS={'voicing':[0],'periodicity':[1],'spectrum':list(range(2,18))}

from segment_stats import acc_segments

def extract(d,indices):
    path=CACHE/'segments_private.npz'
    if path.exists():
        with np.load(path) as c:
            assert np.array_equal(c['indices'],indices)
            return c['targets']
    targets=np.full((len(indices),4,18),np.nan);words=d['word'][indices];users=d['user'][indices];starts=d['starts'][indices]
    records=json.loads((SOURCE/'recordings_private.json').read_text(encoding='utf-8'))
    count=0
    for rec in records:
        word=rec['word'];uid=rec['user']
        if word not in OPT:continue
        stem=Path(rec['stem']);meta=json.loads(stem.with_name(stem.name+'_meta.json').read_text(encoding='utf-8-sig'))
        _,pcm=wavfile.read(stem.parent/meta['full_audio']);assert pcm.dtype==np.int16
        if pcm.ndim==2:pcm=pcm[:,0]
        with np.load(SOURCE/'teacher_records'/f'u{uid:02}_w{word:02}_private.npz') as c:
            rate,seg,_=clock_regions(c['clock_frame_end'],c['clock_host'])
        g=math.gcd(rate,16000);wave=signal.resample_poly(pcm.astype('float32')/32768,16000//g,rate//g)
        t,f0,voiced,clr,period=frame_features(wave)
        host,_=map_receptive_centers(t*rate,799.5*rate/16000,seg)
        for j in np.flatnonzero((words==word)&(users==uid)):
            for b in range(4):
                begin=starts[j]+.75*b;m=(host>=begin)&(host<begin+.75)
                if m.sum()>=10:
                    targets[j,b]=np.r_[voiced[m].mean(),np.median(period[m]),np.median(clr[m],axis=0)]
        count+=1
        if count%30==0:print('AUDIO',count,flush=True)
    assert count==120
    np.savez_compressed(path,indices=indices,targets=targets)
    return targets

def main():
    OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    protocol=dict(fit_words=OPT,folds=FOLDS,bin_seconds=.75,model='ridge alpha=100 on standardized 294 ACC spectral stats',control='cyclic next complete window in same user/word with identical bin position; additional within-window two-bin time shift',gate='true target lower normalized MSE than both shifts in all 3 held-word folds and >=8/10 users versus same-bin wrong window',physical_sync_verified=False)
    (OUT/'protocol_public.json').write_text(json.dumps(protocol,indent=2))
    with np.load(SOURCE/'acc_private.npz') as d:
        idx=np.flatnonzero(np.isin(d['word'],OPT));y=extract(d,idx);x=acc_segments(d,idx)
        u=d['user'][idx];w=d['word'][idx];ordinal=d['ordinal'][idx]
    complete=np.isfinite(y).all((1,2))
    perm=np.arange(len(idx));eligible=np.zeros(len(idx),bool)
    for uid in np.unique(u):
        for word in OPT:
            js=np.flatnonzero((u==uid)&(w==word)&complete);js=js[np.argsort(ordinal[js])]
            if len(js)>=2:perm[js]=np.roll(js,1);eligible[js]=True
    rows=[]
    for fold,held in enumerate(FOLDS):
        tr=eligible&~np.isin(w,held);test=eligible&np.isin(w,held)
        scaler=StandardScaler().fit(x[tr].reshape(-1,x.shape[-1]))
        X=scaler.transform(x.reshape(-1,x.shape[-1])).reshape(x.shape)
        center=y[tr].mean((0,1));scale=y[tr].std((0,1)).clip(1e-6)
        Y=(y-center)/scale
        for arm,labels in [('true',Y),('wrong',Y[perm])]:
            model=Ridge(alpha=100).fit(X[tr].reshape(-1,x.shape[-1]),labels[tr].reshape(-1,18))
            np.savez_compressed(CACHE/f'{arm}_{fold}_private.npz',xmean=scaler.mean_,xscale=scaler.scale_,coef=model.coef_,intercept=model.intercept_)
            pred=model.predict(X.reshape(-1,x.shape[-1])).reshape(len(x),4,18)
            for name,cols in GROUPS.items():
                for uid in range(1,11):
                    hit=test&(u==uid);p=pred[hit][:,:,cols]
                    row=dict(fold=fold,user=uid,arm=arm,feature=name,windows=int(hit.sum()))
                    for target,values in [('paired',Y),('wrong_window',Y[perm]),('wrong_time',np.roll(Y,2,axis=1))]:
                        row[target]=float(((p-values[hit][:,:,cols])**2).mean())
                    rows.append(row)
    chosen=[]
    for name in GROUPS:
        rr=[r for r in rows if r['feature']==name and r['arm']=='true']
        def gain(sub,key):return np.mean([r[key]-r['paired'] for r in sub])
        if all(gain([r for r in rr if r['fold']==f],k)>0 for f in range(3) for k in ['wrong_time','wrong_window']) and sum(gain([r for r in rr if r['user']==i],'wrong_window')>0 for i in range(1,11))>=8:chosen.append(name)
    result=dict(selected=chosen,all_windows=len(x),complete_eligible=int(eligible.sum()),per_user_fold=rows,groups=GROUPS)
    (OUT/'results_public.json').write_text(json.dumps(result,separators=(',',':')))
    print('SELECTED',chosen,eligible.sum(),flush=True)
if __name__=='__main__':
    with threadpool_limits(4):main()

