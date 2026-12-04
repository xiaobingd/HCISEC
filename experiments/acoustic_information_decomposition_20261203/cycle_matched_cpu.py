"""CPU CycleGAN pilot on the frozen ACC query protocol, with matched loss ablation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import content_gap
import run as study
from clock_mapping import clock_regions, map_receptive_centers
from context import CACHE, SOURCE, OPT, FOLDS
from matched_k12_coverage import EN, ZH, make_scorer, write_json
from operating_targets import training_spaces, threshold
from refine_p3_channels import space
from verify import independent_metrics

OUT = study.OUT.parent/'vr_cycle_matched_cpu'
ev = study.ev


def audio_targets(data, idx, cache=None):
    registration = cache is not None
    cache = cache if registration else OUT/'fit_audio_spectra_private.npz'
    if cache.exists():
        with np.load(cache) as f:
            assert np.array_equal(f['indices'],idx)
            return f['audio'], f['valid']
    result = np.zeros((len(idx),1,49,32),dtype=np.float32)
    valid = np.zeros(len(idx),dtype=bool)
    records = json.loads((SOURCE/'recordings_private.json').read_text(encoding='utf8'))
    allowed = study.GALLERY if registration else OPT
    fit = [r for r in records if r['word'] in allowed]
    assert len(fit)==10*len(allowed) and np.isin(data['word'][idx],allowed).all()
    for row in fit:
        user,word = row['user'],row['word']
        stem=Path(row['stem'])
        meta=json.loads(stem.with_name(stem.name+'_meta.json').read_text(encoding='utf-8-sig'))
        _, pcm=wavfile.read(stem.parent/meta['full_audio'])
        assert pcm.dtype==np.int16
        clock_cache=SOURCE/'teacher_records'/f'u{user:02}_w{word:02}_private.npz'
        if registration and not clock_cache.exists():
            clock=np.genfromtxt(stem.with_name(stem.name+'_audio_timestamps.csv'),
                                delimiter=',',names=True,encoding='utf-8-sig')
            end=clock['frame_offset']+clock['frames']
            host=clock['host_callback_perf_counter_s']
            finite=np.isfinite(end)&np.isfinite(host)
            rate,segments,_=clock_regions(end[finite],host[finite])
        else:
            with np.load(clock_cache) as tape:
                rate,segments,_=clock_regions(tape['clock_frame_end'],tape['clock_host'])
        mono=pcm if pcm.ndim==1 else pcm[:,0]
        divisor=math.gcd(rate,16000)
        wave=signal.resample_poly(mono.astype(np.float32)/32768,16000//divisor,rate//divisor)
        _,times,z=signal.stft(wave,16000,nperseg=1600,noverlap=1280,boundary=None,padded=False)
        log_power=np.log(np.maximum(np.abs(z[1:50])**2,1e-20))
        host,regions=map_receptive_centers(times*rate,.05*rate,segments)
        for i in np.flatnonzero((data['user'][idx]==user)&(data['word'][idx]==word)):
            grid=data['starts'][idx[i]]+np.linspace(.13,2.87,32)
            matches=[(lo,hi) for lo,hi in regions if host[lo]<=grid[0] and host[hi-1]>=grid[-1]]
            if len(matches)==1:
                lo,hi=matches[0]
                result[i,0]=np.array([np.interp(grid,host[lo:hi],v[lo:hi]) for v in log_power])
                valid[i]=True
    np.savez_compressed(cache,indices=idx,audio=result,valid=valid)
    if not registration:
        write_json(OUT/'pair_audit_public.json',dict(training_recordings=len(fit),valid=int(valid.sum()),
            eligible=len(idx),development_calibration_query_audio_reads=0,physical_sync_verified=False))
    return result,valid


def conv(ci,co,stride=1,k=3):
    return nn.Sequential(nn.Conv2d(ci,co,k,stride,k//2),nn.InstanceNorm2d(co),nn.LeakyReLU(.2))


class Generator(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.encoder=nn.Sequential(conv(ci,12),conv(12,24,2),conv(24,32,2),conv(32,128,k=1))
        self.decoder=nn.Sequential(conv(128,32,k=1),nn.Upsample(scale_factor=2),conv(32,24),
                    nn.Upsample(scale_factor=2),conv(24,12),nn.Conv2d(12,co,3,padding=1),nn.Tanh())

    def forward(self,x):
        return self.decoder(self.encoder(x))


def discriminator(ci):
    return nn.Sequential(conv(ci,12,2),conv(12,24,2),conv(24,32),nn.Conv2d(32,1,3,padding=1))


def train(a,b,schedule,seed,weight,checkpoint):
    torch.manual_seed(seed)
    g,f,da,db=Generator(3,1),Generator(1,3),discriminator(3),discriminator(1)
    if checkpoint.exists():
        state=torch.load(checkpoint,weights_only=True)
        assert state['steps']==len(schedule) and state['cycle_weight']==weight
        g.load_state_dict(state['G'])
        f.load_state_dict(state['F'])
        return g,f
    initial=study.tensor_hash(g.state_dict())
    gp=list(g.parameters())+list(f.parameters())
    dp=list(da.parameters())+list(db.parameters())
    opt_g=torch.optim.Adam(gp,lr=.0002,betas=(.5,.999))
    opt_d=torch.optim.Adam(dp,lr=.0002,betas=(.5,.999))
    for step,batch in enumerate(schedule,1):
        x,y=a[batch],b[batch]
        opt_g.zero_grad()
        for p in dp:
            p.requires_grad_(False)
        fy,fx=g(x),f(y)
        pair=F.l1_loss(fy,y)+F.l1_loss(fx,x)
        adv=(db(fy)-1).square().mean()+(da(fx)-1).square().mean()
        cycle=F.l1_loss(f(fy),x)+F.l1_loss(g(fx),y) if weight else 0.
        loss=adv+10*pair+weight*cycle
        loss.backward()
        nn.utils.clip_grad_norm_(gp,5,error_if_nonfinite=True)
        opt_g.step()
        for p in dp:
            p.requires_grad_(True)
        opt_d.zero_grad()
        dl=.5*((da(x)-1).square().mean()+da(fx.detach()).square().mean()+
               (db(y)-1).square().mean()+db(fy.detach()).square().mean())
        dl.backward()
        opt_d.step()
    torch.save(dict(G=g.state_dict(),F=f.state_dict(),steps=len(schedule),cycle_weight=weight,
                    initial_sha256=initial),checkpoint)
    return g,f


@torch.no_grad()
def embeddings(g,f,x,with_cycle):
    def pool(v):
        h=g.encoder(v)
        return torch.cat((h.mean((-2,-1)),h.std((-2,-1),unbiased=False)),1).numpy()
    batches=[]
    for v in x.split(32):
        batches.append((pool(v),pool(f(g(v)))) if with_cycle else (pool(v),))
    return [np.concatenate(items).astype(float) for items in zip(*batches)]


def run(_out, private, models, tasks, u,w,roles,provenance,ii,confirmation):
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(SOURCE/'acc_private.npz') as d,np.load(CACHE/'reference_embeddings_private.npz') as ref:
        idx,refs=ref['indices'],ref['embeddings']
        fit_u,fit_w=d['user'][idx],d['word'][idx]
        assert not np.isin(idx,ii).any()
        b,valid=audio_targets(d,idx)
        raw=np.concatenate([d['acc'][idx],d['acc'][ii]]).reshape(-1,3,49,146)
        ordinal=d['ordinal'][ii]
    # The Audio frame grid and ACC resized grid represent the same 3 s query window.
    x=F.interpolate(torch.from_numpy(raw[:,:,:,4:-4]),size=(40,32),mode='bilinear',align_corners=True)
    y=F.interpolate(torch.from_numpy(b),size=(40,32),mode='bilinear',align_corners=True)
    extra={}
    for seed in args.seeds:
        conditions = [(10,('cycle_input',))] if args.joint else [(0,('no_cycle',)),(10,('cycle_input','cycle_path'))]
        names_for_run = ('cycle_input','joint') if args.joint else ('no_cycle','cycle_input','cycle_path')
        spaces={arm:{} for arm in names_for_run}
        for fold,held in enumerate(FOLDS):
            back=np.isin(fit_w,held)
            train_idx=np.flatnonzero(~back & valid)
            assert len(train_idx)>100 and set(fit_w[train_idx])==set(OPT)-set(held)
            def normalize(v):
                z=v[train_idx]
                return ((v-z.mean((0,2,3),keepdim=True))/(3*z.std((0,2,3),keepdim=True).clamp_min(1e-6))).clamp(-1,1)
            a,both=normalize(x),normalize(y)
            rng=np.random.default_rng([seed,fold])
            batches=np.array([rng.choice(train_idx,8,replace=False) for _ in range(args.steps)])
            for weight,names in conditions:
                ck=OUT/f's{seed}_f{fold}_w{weight}_n{args.steps}_private.pt'
                if args.joint and not ck.is_file():
                    raise FileNotFoundError(f'Joint evaluation requires frozen checkpoint {ck.name}')
                g,f=train(a,both,batches,seed,weight,ck)
                zs=embeddings(g,f,torch.cat((a[:len(idx)][back],a[len(idx):])),len(names)>1)
                for arm,z in zip(names,zs):
                    hold=z[:back.sum()]
                    mean,std=hold.mean(0),hold.std(0).clip(1e-6)
                    z=ev.unit((z-mean)/std)
                    train_z=ev.unit(np.column_stack((refs[fold][back],.5*z[:len(hold)])))
                    test_z=ev.unit(np.column_stack((models['ACC'][fold,seed],.5*z[len(hold):])))
                    spaces[arm][fold]=space(train_z,test_z,fit_u[back],fit_w[back])
                    if args.joint:
                        with np.load(private/f'seed{seed}'/f'predictions_fold{fold}_private.npz') as predictions:
                            assert np.array_equal(predictions['indices'],idx)
                            audio_hold=ev.unit(predictions['P3'][back].astype(float))
                        audio_query=ev.unit(models['P3'][fold,seed][:,192:])
                        scale=.5/np.sqrt(2)
                        train_joint=ev.unit(np.column_stack((refs[fold][back],scale*z[:len(hold)],scale*audio_hold)))
                        test_joint=ev.unit(np.column_stack((models['ACC'][fold,seed],scale*z[len(hold):],scale*audio_query)))
                        spaces['joint'][fold]=space(train_joint,test_joint,fit_u[back],fit_w[back])
                print(seed,fold,weight,len(train_idx),flush=True)
        for arm,v in spaces.items():
            extra[arm,seed]=v
    destination=OUT.parent/'vr_cycle_audio_joint' if args.joint else OUT
    content_gap.run(_out,private,models,tasks,u,w,roles,provenance,ii,confirmation,extra,destination)
    reg=np.array([[np.flatnonzero((u==uid)&(w==word)&(ordinal==j))[0]
                   for word in study.GALLERY for j in (0,1)] for uid in ev.USERS]).reshape(10,4,2)
    _,_,cal,test=tasks[-1]
    test=test[~np.isin(w[test],EN+ZH)]
    rows=[]
    for arm,archive in [('ACC','ACC'),('P3','P3')]:
        for seed in args.seeds:
            extra[arm,seed]=training_spaces(private,archive,{k:z for k,z in models[archive].items() if k[1]==seed})
    for (arm,seed),spaces in extra.items():
        scorer=study.cost_scorer(spaces,reg)
        cut=threshold(scorer(cal),u[cal],'far5')
        scores=scorer(test)
        for j,uid in enumerate(ev.USERS):
            rows.append(dict(arm=arm,seed=seed,user=int(uid),
                             **independent_metrics(u[test]==uid,scores[:,j],cut)))
    write_json(destination/'k8_public.json',dict(queries=len(test),calibration=len(cal),rows=rows,
               training_steps=args.steps,generator='compact CPU pilot',
               paired_fusion_weight=.5,actual_query_audio_reads=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--seeds',type=int,nargs='+',choices=ev.SEEDS,default=ev.SEEDS)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--joint',action='store_true',help='Score frozen CycleGAN, acoustic CNN and their equal-budget joint representation.')
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        ev.run(coverage_confirmation=True,coverage_runner=run)
