import sys,json
import numpy as np,torch
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,'experiments/acoustic_information_decomposition_20261203')
import compare_cycle_white_backend as m
torch.set_num_threads(4)
with m.threadpool_limits(4):
 with np.load(m.replay.DATA/'paired_raw_acc_private.npz') as a:
  d={k:a[k] for k in ('user','word','role','sample_id')}
 used,labels,words,vocab,enroll,cal40,query=m.controls.protocol(d)
 fit=m.replay.split(d)['fit']; white_fit=m.fit_cells(d,fit); own=fit[d['user'][fit]==1]
 cal80=np.r_[cal40,enroll[:,:,3].ravel()]; ids=np.r_[cal80,query]
 with np.load(m.controls.BASELINE/'backend_views_private.npz') as a:
  np.testing.assert_array_equal(a['sample_id'],d['sample_id'][used]);base=a['ACC'][0]
 all_acc=m.replay.base_embeddings()
 with np.load(m.cycle.OUT/'frontend_private.npz') as a:
  raw=torch.from_numpy(a['acc'])
 ck=torch.load(m.controls.OUT/'p0/owner01_full_private.pt',map_location='cpu',weights_only=True)
 assert ck['owner']==1 and ck['steps']==4550
 g,f=m.cycle.GeneratorAccToAudio().eval(),m.cycle.GeneratorAudioToAcc().eval()
 g.load_state_dict(ck['G']);f.load_state_dict(ck['F'])
 indices=np.unique(np.r_[own,white_fit,used]); ownrows=np.searchsorted(indices,own)
 with torch.inference_mode():
  encodings=m.cycle.encoding(g,f,m.cycle.scale(raw,own)[indices])
 variants={}
 white,anchor,_=m.pure.white_with_anchor(all_acc[white_fit],d['user'][white_fit],d['word'][white_fit],base)
 variants['ACC']=white,anchor
 for name,z in zip(('full_direct','full_cycle'),encodings):
  transform=StandardScaler().fit(z[ownrows])
  z=m.replay.unit(transform.transform(z))
  train=np.column_stack((all_acc[white_fit],.5*z[np.searchsorted(indices,white_fit)]))/np.sqrt(1.25)
  view=np.column_stack((base,.5*z[np.searchsorted(indices,used)]))/np.sqrt(1.25)
  white,anchor,_=m.pure.white_with_anchor(train,d['user'][white_fit],d['word'][white_fit],view)
  variants[name]=white,anchor
 with np.load(m.OUT/'owner01_fit_private.npz') as a:
  np.testing.assert_array_equal(a['fit_ids'],d['sample_id'][white_fit])
  for arm in ('direct','cycle'):
   train=np.column_stack((all_acc[white_fit],.5*a[arm+'_fit']))/np.sqrt(1.25)
   view=np.column_stack((base,.5*a[arm+'_view']))/np.sqrt(1.25)
   variants['pilot_'+arm]=m.pure.white_with_anchor(train,d['user'][white_fit],d['word'][white_fit],view)[:2]
 original=json.loads((m.OUT/'summary_public.json').read_text())['results']
 truth=labels[ids]==1
 output={}
 for ncal in (40,80):
  output[str(ncal)]={}
  for name,(v,a) in variants.items():
   for enabled in (False,True):
    tag=name+('_anchor' if enabled else '')
    s=m.score_owner(v,a if enabled else None,1,vocab,enroll,ids,words)
    q=s[80:]; y=truth[80:]
    reference=s[:ncal][~truth[:ncal]]
    cut=np.nextafter(np.quantile(reference,.95,method='higher'),np.inf)
    personal=m.replay.metrics(q,y,cut)
    # Preserve the original ten-target calibration pool, replacing U01 alone.
    previous=name.replace('pilot_','').replace('full_','')+('_anchor' if enabled else '')
    previous='ACC'+('_anchor' if enabled else '') if name=='ACC' else previous
    cohort=[]
    for uid in range(2,11):
     with np.load(m.OUT/f'owner{uid:02}_fit_private.npz') as c:
      if name=='ACC':v2,a2=variants['ACC']
      else:
       branch='direct' if name.endswith('direct') else 'cycle'
       tr=np.column_stack((all_acc[white_fit],.5*c[branch+'_fit']))/np.sqrt(1.25)
       ve=np.column_stack((base,.5*c[branch+'_view']))/np.sqrt(1.25)
       v2,a2=m.pure.white_with_anchor(tr,d['user'][white_fit],d['word'][white_fit],ve)[:2]
      cs=m.score_owner(v2,a2 if enabled else None,uid,vocab,enroll,ids,words)
      cohort.extend(cs[:ncal][labels[ids[:ncal]]!=uid])
    cutoff=np.nextafter(np.quantile(np.r_[reference,cohort],.95,method='higher'),np.inf)
    global_result=m.replay.metrics(q,y,cutoff)
    output[str(ncal)][tag]={'personal_threshold':personal,'cohort_threshold':global_result}
    if not name.startswith('full_'):
     old=original[str(ncal)][previous]['per_user'][0]
     for metric in ('far','frr','eer'):
      assert abs(global_result[metric]-old[metric])<1e-8,(tag,metric)
 print(json.dumps({'owner':1,'full_steps':4550,'fit_windows':len(white_fit),'results':output}),flush=True)
