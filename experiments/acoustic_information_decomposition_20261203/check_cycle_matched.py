"""Verify matched initialization and summarize reconstruction diagnostics on training rows."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from cycle_matched_cpu import OUT, SOURCE, FOLDS, Generator


def run():
    with np.load(OUT/'fit_audio_spectra_private.npz') as f, np.load(SOURCE/'acc_private.npz') as d:
        idx,valid=f['indices'],f['valid']
        words=d['word'][idx]
        x=F.interpolate(torch.tensor(d['acc'][idx].reshape(-1,3,49,146)[:,:,:,4:-4]),size=(40,32),
                        mode='bilinear',align_corners=True)
        y=F.interpolate(torch.tensor(f['audio']),size=(40,32),mode='bilinear',align_corners=True)
    results=[]
    for fold,held in enumerate(FOLDS):
        chosen=np.flatnonzero(~np.isin(words,held)&valid)
        def normalized(value):
            v=value[chosen]
            return ((v-v.mean((0,2,3),keepdim=True))/(3*v.std((0,2,3),keepdim=True).clamp_min(1e-6))).clamp(-1,1)
        a,b=normalized(x),normalized(y)
        for seed in (42,43,44):
            h=set()
            for weight in (0,10):
                p=OUT/f's{seed}_f{fold}_w{weight}_n200_private.pt'
                if not p.exists():
                    continue
                ck=torch.load(p,weights_only=True)
                h.add(ck['initial_sha256'])
                g,f=Generator(3,1),Generator(1,3)
                g.load_state_dict(ck['G'])
                f.load_state_dict(ck['F'])
                errors=[]
                with torch.inference_mode():
                    for u,v in zip(a.split(32),b.split(32)):
                        o,p=g(u),f(v)
                        errors.extend(torch.stack([(o-v).abs().mean((1,2,3)),(p-u).abs().mean((1,2,3)),
                             (f(o)-u).abs().mean((1,2,3)),(g(p)-v).abs().mean((1,2,3))],dim=1).tolist())
                results.append(dict(seed=seed,fold=fold,cycle_weight=weight,fit_windows=len(chosen),
                                    reconstruction=np.mean(errors,axis=0).tolist()))
            assert len(h)<=1
    fields=['pair_audio','pair_acc','cycle_acc','cycle_audio']
    (OUT/'training_diagnostics_public.json').write_text(json.dumps(dict(fields=fields,rows=results),
        separators=(',',':')),encoding='utf8')
    print('Number of checked arms:',len(results))


if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        run()
