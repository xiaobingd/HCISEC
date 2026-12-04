"""Resumable CPU replay of the original full-size personal CycleGAN on raw VR ACC."""
import argparse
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

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/identity_kd'))
from mei9_closed_personal_cycle import Generator, Discriminator, pooled
from run_rkd01_vibravox import thresholds, metrics

DATA=ROOT/'outputs/vr261119_10x40_raw_acc'
OUT=ROOT/'outputs/vr_original_personal_cycle_cpu'
USERS=range(1,11)


def write(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    temp.replace(path)


def save(path,value):
    temp=path.with_suffix('.tmp')
    torch.save(value,temp)
    temp.replace(path)


def split(d):
    def cell(u,w):
        ids=np.flatnonzero((d['user']==u)&(d['word']==w))
        assert len(ids)==8
        return ids[np.argsort(d['sample_id'][ids])]
    result={'fit':np.flatnonzero(d['role']=='fit')}
    result['dev']=np.concatenate([cell(u,w)[:1] for u in USERS for w in (8,9,18,19)])
    for name,segment in [('reg',slice(0,3)),('cal',slice(3,5)),('sameword',slice(5,8))]:
        result[name]=np.concatenate([cell(u,w)[segment] for u in USERS for w in (20,21,22,23)])
    result['crossword']=np.concatenate([cell(u,w)[:4] for u in USERS for w in (24,25,26,27,28,29)])
    assert [len(result[k]) for k in ('fit','dev','reg','cal','sameword','crossword')]==[2080,40,120,80,120,240]
    all_rows=np.concatenate(list(result.values()))
    assert len(all_rows)==len(np.unique(all_rows))
    assert (d['role'][result['dev']]=='develop').all()
    return result


def audio_frontend(w):
    w=w.astype(np.float32)
    w-=w.mean()
    f,_,z=signal.stft(w.astype(np.float64),16000,nperseg=4096,noverlap=3072,nfft=16384,
                     boundary=None,padded=False)
    lp=np.log(np.abs(z)**2+1e-20)
    spec=np.array([np.interp(np.geomspace(50,7600,40),f,lp[:,j]) for j in range(lp.shape[1])]).T
    return np.array([np.interp(np.linspace(0,len(row)-1,32),np.arange(len(row)),row) for row in spec],
                    dtype=np.float32)


def prepare():
    cache=OUT/'prepared_private.npz'
    with np.load(DATA/'paired_raw_acc_private.npz') as source:
        identity={k:source[k] for k in ('user','word','role','sample_id')}
        ix=split(identity)
        if cache.exists():
            with np.load(cache) as c:
                return identity,ix,torch.tensor(c['a']),torch.tensor(c['b'])
        a=F.interpolate(torch.tensor(source['spectrum']),size=(40,32),mode='bilinear',align_corners=True).numpy()
        # Wave is a compressed array. Slice to approved fit/dev/registration before feature extraction.
        allowed=np.sort(np.r_[ix['fit'],ix['dev'],ix['reg']])
        b=np.zeros((len(a),1,40,32),dtype=np.float32)
        for i,wave in zip(allowed,source['wave'][allowed]):
            b[i,0]=audio_frontend(wave)
    def scale(x):
        fit=x[ix['fit']]
        mean=fit.mean((0,2,3),keepdims=True)
        std=fit.std((0,2,3),keepdims=True)
        assert np.all(std>0)
        return np.clip((x-mean)/(3*std),-1,1)
    a=scale(a)
    b[allowed]=scale(b)[allowed]
    np.savez_compressed(cache,a=a,b=b,allowed_audio=allowed)
    write(OUT/'protocol_public.json',dict(counts={k:len(v) for k,v in ix.items()},
        shared_steps=4000,shared_batch=16,personal_steps=100,personal_batch=6,
        shared_objective='least-squares GAN + 10 paired L1 + 10 cycle L1',
        original_full_generator=True,backend='RBF SVM C10 gamma scale class balanced',
        fusion='fixed 0.5 input256, archived adapted ACC192 base',
        old_vr_K12_registration=True,fully_same_word_single_template=False,
        development_selection='minimum paired plus bidirectional cycle validation L1',
        audio_file_container_may_decompress_whole=True,query_audio_model_inputs=0,seed=42))
    print('Original frontend ready',flush=True)
    return identity,ix,torch.tensor(a),torch.tensor(b)


def losses(g,f,da,db,x,y):
    fy,fx=g(x),f(y)
    pa,pb=F.l1_loss(fy,y),F.l1_loss(fx,x)
    ca,cb=F.l1_loss(f(fy),x),F.l1_loss(g(fx),y)
    adv=(db(fy)-1).square().mean()+(da(fx)-1).square().mean()
    return adv+10*(pa+pb)+10*(ca+cb),fy,fx


@torch.no_grad()
def validation(g,f,a,b,dev):
    error=[]
    for start in range(0,len(dev),9):
        ids=dev[start:start+9]
        x,y=a[ids],b[ids]
        yy,xx=g(x),f(y)
        error.append(float((yy-y).abs().mean()+(xx-x).abs().mean()+
                           (f(yy)-x).abs().mean()+(g(xx)-y).abs().mean()))
    return float(np.mean(error))


def shared_train(a,b,ix,stop):
    torch.manual_seed(42)
    nets=dict(G=Generator(3,1),F=Generator(1,3),DA=Discriminator(3),DB=Discriminator(1))
    g,f,da,db=nets.values()
    gp=list(g.parameters())+list(f.parameters())
    dp=list(da.parameters())+list(db.parameters())
    og=torch.optim.Adam(gp,lr=.0002,betas=(.5,.999))
    od=torch.optim.Adam(dp,lr=.0002,betas=(.5,.999))
    progress=OUT/'shared_resume_private.pt'
    bestpath=OUT/'shared_original_private.pt'
    start=0
    best=np.inf
    rng=np.random.RandomState(42)
    if progress.exists():
        c=torch.load(progress,weights_only=False,map_location='cpu')
        for name,m in nets.items():
            m.load_state_dict(c[name])
        og.load_state_dict(c['OG'])
        od.load_state_dict(c['OD'])
        rng.set_state(c['rng'])
        start,best=c['step'],c['best']
    began=time.perf_counter()
    def snapshot():
        return {k:m.state_dict() for k,m in nets.items()}
    for step in range(start+1,stop+1):
        lr=.0002*(1 if step<=2000 else (4000-step)/2000)
        for opt in (og,od):
            opt.param_groups[0]['lr']=lr
        ids=rng.choice(ix['fit'],16,replace=False)
        x,y=a[ids],b[ids]
        for p in dp:
            p.requires_grad_(False)
        og.zero_grad()
        loss,fy,fx=losses(g,f,da,db,x,y)
        loss.backward()
        nn.utils.clip_grad_norm_(gp,5,error_if_nonfinite=True)
        og.step()
        for p in dp:
            p.requires_grad_(True)
        od.zero_grad()
        disc=.5*((da(x)-1).square().mean()+da(fx.detach()).square().mean()
                 +(db(y)-1).square().mean()+db(fy.detach()).square().mean())
        disc.backward()
        od.step()
        if step%250==0:
            score=validation(g,f,a,b,ix['dev'])
            if score<best:
                best=score
                save(bestpath,dict(**snapshot(),step=step,best=best))
        if step%25==0 or step==stop:
            save(progress,dict(**snapshot(),step=step,best=best,OG=og.state_dict(),
                               OD=od.state_dict(),rng=rng.get_state()))
            write(OUT/'training_status_public.json',dict(shared_step=step,target=4000,
                    best_dev_L1=None if not np.isfinite(best) else float(best),
                    elapsed_session_s=time.perf_counter()-began))
            print('shared',step,'/ 4000',round(float(loss.detach()),4),flush=True)
    if stop<4000:
        return None
    state=torch.load(bestpath,weights_only=True)
    for name,m in nets.items():
        m.load_state_dict(state[name])
    return nets,state['step']


@torch.no_grad()
def encode(model,x):
    return torch.cat([pooled(model.encoder(b)) for b in x.split(32)]).numpy()


def base_embeddings():
    with np.load(DATA/'paired_raw_acc_private.npz') as paired,np.load(DATA/'stats27_private.npz') as raw:
        assert np.array_equal(raw['sample_id'],paired['sample_id'])
        spec=paired['spectrum'].reshape(len(raw['sample_id']),120,-1)
        features=np.column_stack([spec.mean(-1),spec.std(-1),
            *(s.mean(-1) for s in np.array_split(spec,4,axis=-1)),paired['amplitude'],raw['features']])
    ck=torch.load(DATA/'adapted_acc_private.pt',map_location='cpu',weights_only=True)
    model=nn.Sequential(nn.Linear(features.shape[1],256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,192))
    model.load_state_dict(ck['encoder'])
    with torch.no_grad():
        return F.normalize(model(torch.tensor((features-ck['mean'].numpy())/ck['scale'].numpy(),
                                   dtype=torch.float32))).numpy()


def unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-9)


def evaluate(d,ix,a,b,nets,step):
    g,f,da,db=nets.values()
    for judge in (da,db):
        judge.requires_grad_(False)
    base=base_embeddings()
    fit=StandardScaler().fit(encode(g,a[ix['fit']]))
    relevant=np.r_[ix['reg'],ix['cal'],ix['sameword'],ix['crossword']]
    shared_vec=unit(fit.transform(encode(g,a[relevant])))
    registered=np.arange(len(ix['reg']))
    cal=np.arange(len(ix['reg']),len(ix['reg'])+len(ix['cal']))
    rows=[]
    for uid in USERS:
        candidate=OUT/f'owner{uid:02}_personal_private.pt'
        gg,ff=Generator(3,1),Generator(1,3)
        own=ix['reg'][d['user'][ix['reg']]==uid]
        if candidate.exists():
            ck=torch.load(candidate,weights_only=True)
            gg.load_state_dict(ck['G'])
            ff.load_state_dict(ck['F'])
        else:
            gg.load_state_dict(g.state_dict())
            ff.load_state_dict(f.state_dict())
            params=list(gg.parameters())+list(ff.parameters())
            opt=torch.optim.Adam(params,lr=.00002,betas=(.5,.999))
            rng=np.random.RandomState(9900+uid)
            for _ in range(100):
                k=rng.choice(own,6,replace=False)
                opt.zero_grad()
                loss,_,_=losses(gg,ff,da,db,a[k],b[k])
                loss.backward()
                nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
                opt.step()
            save(candidate,dict(G=gg.state_dict(),F=ff.state_dict(),steps=100))
        feature=unit(fit.transform(encode(gg,a[relevant])))
        for name,view in [('ACC',base[relevant]),('shared',np.column_stack((base[relevant],.5*shared_vec))/np.sqrt(1.25)),
                          ('personal',np.column_stack((base[relevant],.5*feature))/np.sqrt(1.25))]:
            y=d['user'][relevant]==uid
            model=SVC(C=10,gamma='scale',class_weight='balanced').fit(view[registered],y[registered])
            scores=model.decision_function(view)
            cuts=thresholds(scores[cal],y[cal])
            start=len(ix['reg'])+len(ix['cal'])
            for split in ('sameword','crossword'):
                end=start+len(ix[split])
                for label,cut in cuts.items():
                    rows.append(dict(user=uid,method=name,condition=split,calibration=label,
                                     **metrics(scores[start:end],y[start:end],cut)))
                start=end
        write(OUT/'per_user_public.json',rows)
        print('personal',uid,'/ 10 complete',flush=True)
    report={}
    for condition in ('sameword','crossword'):
        report[condition]={}
        for arm in ('ACC','shared','personal'):
            group=[r for r in rows if r['method']==arm and r['condition']==condition and r['calibration']=='Cal_EER']
            report[condition][arm]={m:float(np.mean([r[m] for r in group])) for m in ('eer','far','frr','hter','auc')}
    write(OUT/'summary_public.json',dict(selected_shared_step=step,results=report,users=10))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--stop-after',type=int,default=4000)
    p.add_argument('--evaluate-checkpoint',type=Path,
                   help='Optional diagnostic on a saved shared checkpoint in a separate output directory.')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        identity,indices,a,b=prepare()
        if args.evaluate_checkpoint:
            state=torch.load(args.evaluate_checkpoint,map_location='cpu',weights_only=True)
            models=(dict(G=Generator(3,1),F=Generator(1,3),DA=Discriminator(3),DB=Discriminator(1)),
                    state['step'])
            for name,module in models[0].items():
                module.load_state_dict(state[name])
            OUT=OUT/f'checkpoint_{state["step"]:04d}_diagnostic'
            OUT.mkdir(exist_ok=True)
        else:
            models=shared_train(a,b,indices,args.stop_after)
        if models is not None:
            evaluate(identity,indices,a,b,*models)
