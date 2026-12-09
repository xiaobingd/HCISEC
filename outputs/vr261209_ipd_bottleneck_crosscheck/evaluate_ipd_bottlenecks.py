"""Score three IPD bottlenecks with train-only folding and calibration."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import evaluate_cycle_three_bottlenecks as shared

base=shared.base
root=base.replay.ROOT
work=root/"work/ipd_bottleneck_crosscheck"
out=root/"outputs/vr261209_ipd_bottleneck_crosscheck"
ids,u,w,reg,cal,q=base.protocol()
fit=reg.ravel()
ev=np.r_[cal,q]
assert np.unique(np.r_[fit,ev]).size==3200
acc=base.train_acc(ids,u,reg)
wf=reg[:,:,0].ravel()
arms=("P0","P1","P2","P3")
rows={key:[] for key in arms}
torch.set_num_threads(2)
with threadpool_limits(2):
    for owner in range(1,11):
        name=work/f"u{owner:02}_private.npz"
        deadline=time.monotonic()+900
        while not name.exists():
            if time.monotonic()>deadline: raise TimeoutError(name)
            time.sleep(4)
        result={key:[] for key in arms}
        def score(z):
            white=base.matched.pure.white_with_anchor(z[wf],u[wf],w[wf],z)[0]
            return base.matched.score_owner(white,None,owner,np.arange(40),reg,ev,w)
        result["P0"].append(score(acc))
        with np.load(name,allow_pickle=False) as file:
            data=file["features"]
        assert data.shape==(3,3200,3,256) and np.isfinite(data).all()
        for raw in data:
            z=np.stack([StandardScaler().fit(raw[fit,j]).transform(raw[:,j]) for j in range(3)],axis=1)
            aligned,_=shared.fit_projection(z,reg,u,1.)
            for arm,feat in (("P1",z[:,0]),("P2",z[:,2]),("P3",aligned)):
                result[arm].append(score(np.column_stack((acc,.5*base.replay.unit(feat)))/np.sqrt(1.25)))
        for arm,path in result.items():
            c,s=np.split(np.mean(path,axis=0),[len(cal)])
            threshold=np.nextafter(np.quantile(c[u[cal]!=owner],.95,method="higher"),np.inf)
            rows[arm].append(dict(user=owner,**base.replay.metrics(s,u[q]==owner,threshold)))
        print("Scored",owner,flush=True)
    fields=("eer","far","frr","hter","auc")
    summary={arm:{k:float(np.mean([r[k] for r in values])) for k in fields} for arm,values in rows.items()}
    old=json.loads((out/"frequency_template_results_public.json").read_text())
    for k in fields: np.testing.assert_allclose(summary["P0"][k],old["summary"]["ACC192"][k],atol=1e-10)
    rows["P4"]= [r for r in old["per_user"] if r["method"]=="M3_fused"]
    summary["P4"]=old["summary"]["M3_fused"]
    summary["P4_ACC_CNN_control"]=old["summary"]["P0_fused"]
    (out/"bottleneck_results_public.json").write_text(json.dumps(dict(summary=summary,per_user=rows,
        protocol="M3 replay, score average across three folds, ACC192 plus 0.5 unit bottleneck for P1-P3; P4 is archived M3 generation plus CNN score fusion"),indent=2))
    print(json.dumps(summary),flush=True)
