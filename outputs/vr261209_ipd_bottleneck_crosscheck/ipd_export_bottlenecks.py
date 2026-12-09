"""Extract all three frozen M3 views on ACC-only recordings."""
import sys
from pathlib import Path
import numpy as np
import torch
from run_all40_mei_identity_cycle import Generator, pooled

d=Path(sys.argv[1])
with np.load(d/"acc_private.npz") as cache:
    x=torch.from_numpy(cache["acc"]).cuda()
for owner in range(1,11):
    dest=d/f"u{owner:02}_private.npz"
    if dest.exists():
        continue
    folds=[]
    for h in range(3):
        ck=torch.load(d.parent/f"fold{h}/u{owner:02}_M3.pt",map_location="cuda",weights_only=True)
        assert ck["owner"]==owner and ck["held"]==h
        n=ck["normalization"]
        g,f=Generator(3,1).cuda().eval(),Generator(1,3).cuda().eval()
        g.load_state_dict(ck["G"]);f.load_state_dict(ck["F"])
        with torch.inference_mode():
            result=[]
            for batch in x.split(64):
                z1=g.encoder(((batch-n["xm"])/n["xs"]).clamp(-1,1))
                z2=f.encoder(g.decoder(z1))
                z3=g.encoder(f.decoder(z2))
                result.append(torch.stack([pooled(z) for z in (z1,z2,z3)],dim=1).cpu())
            folds.append(torch.cat(result).numpy())
    tmp=dest.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh,features=np.stack(folds))
    tmp.replace(dest)
    print(owner,flush=True)
