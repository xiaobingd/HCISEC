import copy,json
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from validate_audio_teacher import OUT,CK,mei,model,readout,learn

def main():
    ids,u,w,r,c,q=mei.base.protocol()
    all_rows=np.r_[c,q]
    n=len(c)
    raw=mei.three_axis_acc(ids)
    waves=mei.registration.enrollment_waveforms(ids[r.ravel()])
    real=torch.from_numpy(np.stack([mei.mei_audio(a) for a in waves])[:,None])
    teacher_path=CK/'audio_full_r_private.pt'
    if teacher_path.exists():
        z=torch.load(teacher_path,weights_only=True)
        net=model(1)
        net.load_state_dict(z['model'])
        mean,sd=z['mean'],z['sd']
    else:
        net,mean,sd=learn(real,[0,1,2],1)
        torch.save(dict(model=net.state_dict(),mean=mean,sd=sd),teacher_path)
    net.eval().requires_grad_(False)
    def embed(a):
        return net(((a-mean)/sd).contiguous(memory_format=torch.channels_last))
    reg_audio=readout(net,real,mean,sd).reshape(10,40,3,192)
    prototypes=F.normalize(reg_audio.mean(2),dim=-1)
    real=real.reshape(10,120,1,40,32)
    r_acc=raw[r.reshape(10,120)]
    ref=mei.base.train_acc(ids,u,r)
    ix=r[:,:,0].ravel()
    white=mei.base.matched.pure.white_with_anchor(ref[ix],u[ix],w[ix],ref)[0]
    for owner in range(10):
        uid=owner+1
        path=OUT/f'owner{uid:02}_adaptation_public.json'
        if path.exists():
            continue
        p=mei.OUT.parent/'ten_user_repeat'/f'u{uid:02}_mei_private.pt'
        if not p.exists():
            p=mei.OUT/f'u{uid:02}_mei_private.pt'
        state=torch.load(p,map_location='cpu',weights_only=True)
        assert state['owner']==uid and state['steps']==2800 and 'holdout_take' not in state
        g=mei.Generator(3,1).to(memory_format=torch.channels_last)
        f=mei.Generator(1,3).eval().to(memory_format=torch.channels_last).requires_grad_(False)
        g.load_state_dict(state['G'])
        f.load_state_dict(state['F'])
        g.encoder.requires_grad_(False)
        gv=r_acc[owner]
        xa=mei.acc_scale(r_acc.flatten(0,1),gv).reshape(10,120,3,40,32)
        test=mei.acc_scale(raw[all_rows],gv)
        ar=real[owner]
        mu=ar.mean()
        s=3*ar.std(unbiased=False)
        y=((ar-mu)/s).clamp(-1,1)
        own_proto=reg_audio[owner]
        loo=F.normalize(own_proto.sum(1,keepdim=True)-own_proto,dim=-1).reshape(120,192)
        rng=np.random.default_rng(42+uid)
        episodes=[(rng.choice(120,8,replace=False),rng.choice([j for j in range(10) if j!=owner],8))
                  for _ in range(100)]
        base_score=mei.base.matched.score_owner(white,None,uid,np.arange(40),r,all_rows,w)
        truth=u[all_rows]==uid
        def metrics(z):
            neg=z[:n][~truth[:n]]
            return {str(p):mei.base.replay.metrics(z[n:],truth[n:],
                np.nextafter(np.quantile(neg,p,method='higher'),np.inf)) for p in (.95,.99)}
        def terms(gen,episode):
            i,j=episode
            a=xa[owner,i].contiguous(memory_format=torch.channels_last)
            b=y[i].contiguous(memory_format=torch.channels_last)
            ab=gen(a)
            ba=f(b)
            keep=10*(F.l1_loss(ab,b)+F.l1_loss(f(ab),a)+F.l1_loss(gen(ba),b))
            pos=(embed(ab*s+mu)*loo[i]).sum(1)
            neg=(embed(gen(xa[j,i].contiguous(memory_format=torch.channels_last))*s+mu)*loo[i]).sum(1)
            return keep,(1-pos).mean(),F.relu(.2+neg-pos).mean()
        params=[p for p in g.parameters() if p.requires_grad]
        gradients=[torch.cat([a.flatten() for a in torch.autograd.grad(loss,params,retain_graph=True)])
                   for loss in terms(g,episodes[0])]
        norms=[float(v.norm()) for v in gradients]
        weights=[.5*norms[0]/v if v>1e-10 else 0. for v in norms[1:]]
        rows={'P0_ACC192':metrics(base_score)}
        for arm in ('P1','P2','P3','P4'):
            m=copy.deepcopy(g)
            if arm!='P1':
                opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-5,betas=(.5,.999))
                for ep in episodes:
                    loss,pres,rej=terms(m,ep)
                    if arm in ('P3','P4'):
                        loss=loss+weights[0]*pres
                    if arm=='P4':
                        loss=loss+weights[1]*rej
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                torch.save(dict(G=m.state_dict(),owner=uid,steps=100,arm=arm),CK/f'owner{uid:02}_{arm}_private.pt')
            m.eval()
            with torch.inference_mode():
                parts=[]
                for v in test.split(32):
                    fake=m(v.contiguous(memory_format=torch.channels_last))
                    parts.append(embed(fake*s+mu))
                z=torch.cat(parts)
                fake_score=(z*prototypes[owner,w[all_rows]]).sum(1).numpy()
            def standardized(score):
                neg=score[:n][~truth[:n]]
                return (score-neg.mean())/max(neg.std(),1e-8)
            mixed=.75*standardized(base_score)+.25*standardized(fake_score)
            rows[arm]=dict(fake_audio=metrics(fake_score),fused_ACC192=metrics(mixed))
            print(uid,arm,rows[arm]['fused_ACC192']['0.95']['hter'],flush=True)
        path.write_text(json.dumps(dict(user=uid,rows=rows,gradient_norms=norms,weights=weights),indent=2))

if __name__=='__main__':
    torch.set_num_threads(6)
    with threadpool_limits(6):
        main()

