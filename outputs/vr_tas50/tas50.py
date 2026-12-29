import numpy as np,torch
from torch.nn import functional as F
torch.set_num_threads(1)
def norm(x):return F.normalize(x,dim=-1)
def ten(x):return torch.as_tensor(x,dtype=torch.float32)
def stats(s):
    t=s.topk(5,dim=-1).values
    return t.mean(-1),t.std(-1,unbiased=False).clamp_min(.02)
def trainbank(E,Q):
    # B episodes, 9 users, D. Training pairs are enrollment-only.
    e,q=norm(ten(E)),norm(ten(Q))
    assert e.shape==q.shape and e.shape[1]==9
    init=norm(torch.stack((e.mean(0),q.mean(0)),1))
    bank=torch.nn.Parameter(init.clone())
    bn=torch.nn.BatchNorm1d(1)
    opt=torch.optim.Adam([bank,*bn.parameters()],lr=.001)
    label=torch.arange(9).repeat(len(e))
    eye=torch.eye(9,dtype=torch.bool)
    sim=e@q.transpose(1,2)
    def side(z):
        raw=(z@norm(bank).flatten(0,1).T).reshape(len(z),9,9,2).amax(-1)
        penal=torch.where(eye,torch.cos(raw.clamp(-.99999,.99999).acos()+.5),raw)
        return stats(penal)+(F.cross_entropy(30*raw.flatten(0,1),label),)
    for step in range(40):
        a,b,l=side(e)
        c,d,r=side(q)
        score=.5*((sim-a[:,:,None])/b[:,:,None]+(sim-c[:,None])/d[:,None])
        z=bn(score.reshape(-1,1)).reshape_as(score)
        loss=(F.softplus(-z[:,eye]).mean()+F.softplus(z[:,~eye]).mean())/(2*np.log(2))+.05*(l+r)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([bank],5,error_if_nonfinite=True)
        opt.step()
    return init,norm(bank.detach())
@torch.no_grad()
def evaluate(p,x,banks):
    # [N,9,D] optional query-specific templates. Mask claimed identity for both sides.
    p,x=ten(p),ten(x)
    s=(p*x[:,None]).sum(-1)
    vals=[s]
    for bank in banks:
        b=bank.flatten(0,1).T
        a,d=stats((p@b).reshape(-1,9,9,2).amax(-1).masked_fill(torch.eye(9,dtype=torch.bool),-1e4))
        m,t=stats((x@b).reshape(-1,1,9,2).amax(-1).masked_fill(torch.eye(9,dtype=torch.bool),-1e4))
        vals.append(.5*((s-a)/d+(s-m)/t))
    return torch.stack(vals).numpy()
