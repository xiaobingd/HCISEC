"""Frozen Mei generators with registration-only alignment of three bottlenecks."""
import argparse

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

import run_all40_mei_identity_cycle as mei

base = mei.base
OUT = base.OUT / 'three_bottlenecks'
STEPS = 400


@torch.inference_mode()
def extract(owner, raw, enrollment):
    folder = mei.OUT if owner in (2, 3) else base.OUT / 'ten_user_repeat'
    state = torch.load(folder / f'u{owner:02}_mei_private.pt', map_location='cpu', weights_only=True)
    assert (state['owner'], state['steps'], state['method']) == (owner, 2800, 'mei')
    g, f = mei.Generator(3,1).eval(), mei.Generator(1,3).eval()
    g.load_state_dict(state['G']); f.load_state_dict(state['F'])
    raw = mei.acc_scale(raw, raw[enrollment])
    batches = []
    for x in raw.split(32):
        first = g.encoder(x)
        reverse = f.encoder(g.decoder(first).clamp(-1,1))
        after = g.encoder(f.decoder(reverse).clamp(-1,1))
        batches.append(torch.stack([mei.pooled(z) for z in (first, reverse, after)], dim=1))
    return torch.cat(batches).numpy()


class IdentityProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.views = nn.ModuleList([nn.Sequential(nn.Linear(256,128), nn.GELU(), nn.Linear(128,64))
                                    for _ in range(3)])
        self.classifier = nn.Linear(64,10,bias=False)

    def forward(self, x):
        u = torch.stack([F.normalize(head(x[:,i]),dim=1) for i,head in enumerate(self.views)],dim=1)
        shared = F.normalize(u.mean(1), dim=1)
        return u, shared


def fit_projection(z, enrollment, users, weight):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    x = torch.tensor(z, dtype=torch.float32)
    labels = torch.tensor(users-1, dtype=torch.long)
    model = IdentityProjection()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bank = enrollment.reshape(10,-1)
    for _ in range(STEPS):
        batch = np.array([rng.choice(cells,8,replace=False) for cells in bank]).ravel()
        u, shared = model(x[batch]); y = labels[batch]
        logits = 16*shared@F.normalize(model.classifier.weight).T
        agreement = 1 - (u[:,[0,0,1]]*u[:,[1,2,2]]).sum(-1).mean()
        loss = F.cross_entropy(logits,y) + weight*agreement
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.inference_mode():
        projected, shared = model.eval()(x)
    return shared.numpy(), projected.numpy()


def run(owner):
    ids, users, words, enroll, cal, query = base.protocol()
    assert not np.intersect1d(enroll, np.r_[cal,query]).size
    assert not np.intersect1d(cal,query).size
    raw = extract(owner, mei.three_axis_acc(ids), enroll[owner-1].ravel())
    fit = enroll.ravel()
    z = np.stack([StandardScaler().fit(raw[fit,i]).transform(raw[:,i]) for i in range(3)],axis=1)
    p0, _ = fit_projection(z, enroll, users, 0.)
    p1, aligned = fit_projection(z, enroll, users, 1.)
    acc = base.train_acc(ids,users,enroll)
    arms = {'ACC':acc}
    unit = base.replay.unit
    for key, vectors in [('z1',z[:,0]),('z2',z[:,1]),('z3',z[:,2]),
                         ('concat',np.column_stack([unit(z[:,i]) for i in range(3)])),
                         ('identity_only',p0),('aligned_identity',p1)]:
        arms[key] = np.column_stack((acc,.5*unit(vectors)))/np.sqrt(1.25)
    results = {'white':{},'rbf':{}}
    evaluation = np.r_[cal,query]
    negative, truth = users[cal]!=owner, users[query]==owner
    white_fit = enroll[:,:,0].ravel()
    for key, feat in arms.items():
        whitened = base.matched.pure.white_with_anchor(feat[white_fit], users[white_fit], words[white_fit], feat)[0]
        scores = base.matched.score_owner(whitened,None,owner,base.WORDS,enroll,evaluation,words)
        rbf = np.empty(len(evaluation))
        for w in base.WORDS:
            train = enroll[:,w].ravel()
            test = words[evaluation]==w
            head = SVC(C=10,gamma='scale',class_weight='balanced').fit(feat[train],users[train]==owner)
            rbf[test] = head.decision_function(feat[evaluation[test]])
        for name, score in [('white',scores),('rbf',rbf)]:
            c,q = np.split(score,[len(cal)])
            cut = np.nextafter(np.quantile(c[negative],.95,method='higher'),np.inf)
            results[name][key] = base.replay.metrics(q,truth,cut)
    agreement = (aligned[:,[0,0,1]]*aligned[:,[1,2,2]]).sum(-1)
    summary = dict(owner=owner, words=40, projection_steps=STEPS, generator_steps=2800,
                   train_takes=[1,2,3], cal_takes=[4,5], query_takes=[6,7,8],
                   alignment_cosine_training=float(agreement[fit].mean()),
                   alignment_cosine_query=float(agreement[query].mean()), results=results)
    base.replay.write(OUT/f'u{owner:02}_three_bottleneck_public.json',summary)
    print(f'U{owner:02} three-bottleneck evaluation complete',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True, type=int, choices=range(1,11))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run(args.owner)
