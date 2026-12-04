"""Independent per-owner replay using legacy CycleGAN networks and WGAN-GP."""
import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import replay_original_vr_cycle as replay

LEGACY=replay.ROOT/'work/legacy_cyclegan_source_20261019'
sys.path.insert(0,str(LEGACY))
from model_drop import GeneratorAccToAudio, GeneratorAudioToAcc, DiscriminatorAcc, DiscriminatorAudio
from loss_new import WGANLoss, generator_loss

OUT=replay.ROOT/'outputs/vr_independent_original_cyclegan'
DEVICE=torch.device('cpu')


def load_training_helpers():
    path=LEGACY/'train_cyclegan.py'
    requested={'FrequencyAwareLoss','SpectralSmoothLoss','FeatureMatchingLoss','get_dynamic_lambda'}
    src=ast.parse(path.read_text(encoding='utf-8-sig'))
    body=[node for node in src.body if getattr(node,'name',None) in requested]
    assert len(body)==len(requested)
    ns={'torch':torch,'nn':nn,'F':F}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),ns)
    return ns


helpers=load_training_helpers()


def gradient_penalty(d,real,fake):
    mix=torch.rand((len(real),1,1,1),device=real.device)
    value=(mix*real+(1-mix)*fake.detach()).requires_grad_(True)
    output=d(value)
    grad,=torch.autograd.grad(output,value,grad_outputs=torch.ones_like(output),create_graph=True)
    return (grad.flatten(1).norm(dim=1).sub(1).square()).mean()


def mel(w):
    f,_,z=signal.stft(w.astype(np.float32),16000,nperseg=400,noverlap=240,nfft=512,
                     boundary=None,padded=False)
    positions=np.linspace(2595*np.log10(1+50/700),2595*np.log10(1+7600/700),42)
    hz=700*(10**(positions/2595)-1)
    filters=np.maximum(0,np.minimum(
        (f[None]-hz[:-2,None])/(hz[1:-1,None]-hz[:-2,None]),
        (hz[2:,None]-f[None])/(hz[2:,None]-hz[1:-1,None])))
    p=np.log(np.maximum(filters@np.abs(z)**2,1e-20))
    return np.array([np.interp(np.linspace(0,len(row)-1,32),np.arange(len(row)),row) for row in p],
                    dtype=np.float32)


def prepare():
    path=OUT/'frontend_private.npz'
    with np.load(replay.DATA/'paired_raw_acc_private.npz') as src:
        d={k:src[k] for k in ('user','word','role','sample_id')}
        ix=replay.split(d)
        if path.is_file():
            with np.load(path) as data:
                assert np.array_equal(data['sample_id'],d['sample_id'])
                return d,ix,torch.tensor(data['acc']),torch.tensor(data['audio'])
        # log(sum of XYZ power) is the single ACC channel required by the original network.
        spec=src['spectrum']
        mag=np.logaddexp.reduce(spec,axis=1,keepdims=True)
        mag=F.interpolate(torch.from_numpy(mag),size=(40,32),mode='bilinear',align_corners=True)
        audio=np.zeros((len(spec),1,40,32),dtype=np.float32)
        wave=src['wave'][ix['fit']]
        for i,x in zip(ix['fit'],wave):
            audio[i,0]=mel(x)
    np.savez_compressed(path,acc=mag.numpy(),audio=audio,sample_id=d['sample_id'])
    return d,ix,mag,torch.tensor(audio)


def scale(x,fit):
    mean,std=x[fit].mean(),x[fit].std(unbiased=False)
    assert float(std)>0
    return ((x-mean)/(3*std)).clamp(-1,1)


def models():
    return dict(G=GeneratorAccToAudio(),F=GeneratorAudioToAcc(),
                DA=DiscriminatorAcc(use_spectral_norm=True),
                DB=DiscriminatorAudio(use_spectral_norm=True))


def train(uid,a,b,fit,steps):
    assert len(fit)==208
    out=OUT/f'owner{uid:02}_n{steps}_private.pt'
    state=models()
    if out.exists():
        ck=torch.load(out,weights_only=True)
        assert ck['owner']==uid and ck['steps']==steps
        state['G'].load_state_dict(ck['G'])
        state['F'].load_state_dict(ck['F'])
        return state['G'].eval(),state['F'].eval(),ck['trace']
    torch.manual_seed(42)
    # Reinitialize every owner with the same deterministic seed, with no parameter sharing.
    state=models()
    g,f,da,db=state.values()
    gen=list(g.parameters())+list(f.parameters())
    og=torch.optim.Adam(gen,lr=.0001,betas=(.5,.999))
    judges=[(da,torch.optim.Adam(da.parameters(),lr=.0002,betas=(.5,.999))),
            (db,torch.optim.Adam(db.parameters(),lr=.0002,betas=(.5,.999)))]
    rand=np.random.default_rng(42+uid)
    wgan=WGANLoss()
    freq=helpers['FrequencyAwareLoss']()
    smooth=helpers['SpectralSmoothLoss']()
    feat=helpers['FeatureMatchingLoss']()
    trace=[]
    started=time.perf_counter()
    schedule=np.concatenate([rand.permutation(fit) for _ in range(int(np.ceil(2*steps/len(fit))))])[:2*steps]
    for i in range(steps):
        epoch=int(i*349/max(steps-1,1))
        v=helpers['get_dynamic_lambda'](epoch)
        ids=schedule[2*i:2*i+2]
        x,y=a[ids],b[ids]
        for d,_ in judges:
            d.requires_grad_(True)
        with torch.no_grad():
            ga,fb=g(x),f(y)
        for _ in range(5 if epoch<50 else 2):
            for (d,opt),real,fake in zip(judges,(x,y),(fb,ga)):
                opt.zero_grad()
                loss=wgan.discriminator_loss(d(real),d(fake))+10*gradient_penalty(d,real,fake)
                loss.backward()
                opt.step()
        for d,_ in judges:
            d.requires_grad_(False)
        og.zero_grad()
        ga,fb=g(x),f(y)
        xa,yb=f(ga),g(fb)
        dx,fx=da(fb,return_feats=True)
        dy,fy=db(ga,return_feats=True)
        _,rx=da(x,return_feats=True)
        _,ry=db(y,return_feats=True)
        args=(v['adv'],v['rec'],v['cycle'],v['identity'])
        loss=generator_loss(dx,x,fb,xa,f(x),*args)[0]+generator_loss(dy,y,ga,yb,g(y),*args)[0]
        loss=loss+v['feat_match']*(feat(rx,fx)+2*feat(ry,fy))+v['freq']*freq(xa,x)
        loss=loss+v['smooth']*(smooth(fb)+smooth(xa))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen,1,error_if_nonfinite=True)
        og.step()
        if i==0 or (i+1)%8==0 or i+1==steps:
            trace.append(dict(step=i+1,loss=float(loss.detach()),rec=float(F.l1_loss(ga,y)),elapsed=time.perf_counter()-started))
            print('owner',uid,'step',i+1,'/',steps,round(trace[-1]['elapsed'],1),flush=True)
    replay.save(out,dict(owner=uid,steps=steps,G=g.state_dict(),F=f.state_dict(),trace=trace))
    return g.eval(),f.eval(),trace


@torch.no_grad()
def encoding(g,f,x):
    before_up=[]
    for layer in g.model:
        if isinstance(layer,nn.ConvTranspose2d):
            break
        before_up.append(layer)
    encode=nn.Sequential(*before_up)
    def pool(h):
        return torch.cat((h.mean((2,3)),h.std((2,3),unbiased=False)),dim=1)
    pairs=[]
    for b in x.split(16):
        pairs.append((pool(encode(b)),pool(encode(f(g(b))))))
    return [torch.cat(v).numpy() for v in zip(*pairs)]


def run(args):
    OUT.mkdir(exist_ok=True)
    d,ix,raw,mel_spec=prepare()
    base=replay.base_embeddings()
    used=np.r_[ix['reg'],ix['cal'],ix['sameword'],ix['crossword']]
    off=np.cumsum([0]+[len(ix[n]) for n in ('reg','cal','sameword','crossword')])
    assert not np.isin(ix['fit'],used).any()
    for uid in args.owners:
        result=OUT/f'owner{uid:02}_n{args.steps}_public.json'
        scores_path=OUT/f'owner{uid:02}_n{args.steps}_scores_private.npz'
        if result.exists() and scores_path.is_file():
            continue
        fit=ix['fit'][d['user'][ix['fit']]==uid]
        assert np.all(d['user'][fit]==uid)
        acc,audio=scale(raw,fit),scale(mel_spec,fit)
        g,f,trace=train(uid,acc,audio,fit,args.steps)
        zs=encoding(g,f,acc[np.r_[fit,used]])
        views={'ACC':base[used]}
        for name,z in zip(('independent_input','independent_cycle'),zs):
            trans=StandardScaler().fit(z[:len(fit)])
            profile=replay.unit(trans.transform(z[len(fit):]))
            views[name]=np.column_stack((base[used],.5*profile))/np.sqrt(1.25)
        rows=[]
        target=d['user'][used]==uid
        strict={}
        for arm,view in views.items():
            model=SVC(C=10,gamma='scale',class_weight='balanced').fit(view[:off[1]],target[:off[1]])
            score=model.decision_function(view)
            cuts=replay.thresholds(score[off[1]:off[2]],target[off[1]:off[2]])
            for stage,o in [('sameword',2),('crossword',3)]:
                for rule,cut in cuts.items():
                    sl=slice(off[o],off[o+1])
                    rows.append(dict(user=uid,method=arm,stage=stage,rule=rule,
                              **replay.metrics(score[sl],target[sl],cut)))
            # Strict rule: every claim uses only the registrations for the spoken word.
            word_scores=np.empty(off[3]-off[1],dtype=float)
            for w in np.unique(d['word'][ix['reg']]):
                fit_word=np.flatnonzero(d['word'][used[:off[1]]]==w)
                eval_word=np.flatnonzero(d['word'][used[off[1]:off[3]]]==w)
                assert len(fit_word)==30 and len(eval_word)==50
                head=SVC(C=10,gamma='scale',class_weight='balanced')
                head.fit(view[fit_word],target[fit_word])
                word_scores[eval_word]=head.decision_function(view[off[1]+eval_word])
            cal_n=off[2]-off[1]
            strict[arm]=word_scores
            cuts=replay.thresholds(word_scores[:cal_n],target[off[1]:off[2]])
            for rule,cut in cuts.items():
                rows.append(dict(user=uid,method=arm,stage='strict_sameword',rule=rule,
                     **replay.metrics(word_scores[cal_n:],target[off[2]:off[3]],cut)))
        np.savez_compressed(scores_path,users=d['user'][used[off[1]:off[3]]],
                            calibration_count=off[2]-off[1],**strict)
        replay.write(result,dict(user=uid,train_pairs=len(fit),shared_initialization=False,
                                  registration_audio=False,query_audio=False,trace=trace,rows=rows))
        print('owner',uid,'completed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--owners',type=int,nargs='+',choices=range(1,11),default=list(range(1,11)))
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        run(args)
