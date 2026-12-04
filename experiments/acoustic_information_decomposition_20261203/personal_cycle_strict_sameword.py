"""Strict same-word K2 comparison with registration-window-only Audio."""
import argparse
import json
import os
import wave

import numpy as np
from scipy import signal
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import cycle_matched_cpu as cycle
import personal_cycle_multiscale_joint as personal
import run as study
from clock_mapping import clock_regions
from context import CACHE, FOLDS, SOURCE
from matched_k12_coverage import EN, ZH, make_scorer, write_json
from operating_targets import training_spaces
from refine_p3_channels import space
from verify import independent_metrics

OUT=cycle.OUT.parent/'vr_personal_cycle_strict_sameword'
ev=study.ev


def registration_spectra(data, registrations):
    path=OUT/'registration_audio_private.npz'
    if path.is_file():
        with np.load(path) as saved:
            assert np.array_equal(saved['indices'],registrations)
            return saved['spectra'],saved['valid']
    rows=json.loads((SOURCE/'recordings_private.json').read_text(encoding='utf8'))
    records={(r['user'],r['word']):cycle.Path(r['stem']) for r in rows}
    specs=np.zeros((len(registrations),1,49,32),dtype=np.float32)
    ok=np.zeros(len(registrations),dtype=bool)
    # Open only registration ranges from each WAV. Host-clock calibration uses callback metadata.
    tx=(np.arange(48000)+.5)/16000
    frame_grid=np.linspace(.13,2.87,32)
    ids_u,ids_w,starts=data['user'],data['word'],data['starts']
    for pair in range(0,len(registrations),2):
        indices=registrations[pair:pair+2]
        user,word=int(ids_u[indices[0]]),int(ids_w[indices[0]])
        assert np.all(ids_u[indices]==user) and np.all(ids_w[indices]==word)
        stem=records[user,word]
        meta=json.loads(stem.with_name(stem.name+'_meta.json').read_text(encoding='utf-8-sig'))
        clock=np.genfromtxt(stem.with_name(stem.name+'_audio_timestamps.csv'),delimiter=',',
                           names=True,encoding='utf-8-sig')
        end=clock['frame_offset']+clock['frames']
        host=clock['host_callback_perf_counter_s']
        valid=np.isfinite(end)&np.isfinite(host)
        _,segments,_=clock_regions(end[valid],host[valid])
        with wave.open(str(stem.parent/meta['full_audio']),'rb') as wav:
            assert wav.getsampwidth()==2 and wav.getcomptype()=='NONE'
            for offset,index in enumerate(indices):
                start=float(starts[index])
                for segment in segments:
                    slope,intercept=segment['slope'],segment['intercept']
                    lo=int(np.ceil((start-intercept)/slope))
                    hi=int(np.floor((start+3-intercept)/slope))
                    if not (0<=lo<hi<=wav.getnframes() and segment['pcm_start']<=lo
                            and hi<=segment['pcm_end']):
                        continue
                    wav.setpos(lo)
                    pcm=np.frombuffer(wav.readframes(hi-lo),dtype='<i2').reshape(-1,wav.getnchannels())[:,0]
                    t=intercept+slope*np.arange(lo,hi)-start
                    x=np.interp(tx,t,pcm.astype(np.float32)/32768)
                    _,t,z=signal.stft(x,16000,nperseg=1600,noverlap=1280,boundary=None,padded=False)
                    log=np.log(np.maximum(np.abs(z[1:50])**2,1e-20))
                    specs[pair+offset,0]=np.array([np.interp(frame_grid,t,band) for band in log])
                    ok[pair+offset]=True
                    break
    temporary=path.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(temporary,indices=registrations,spectra=specs,valid=ok)
    temporary.replace(path)
    return specs,ok


def normalize(value,fit):
    return ((value-fit.mean((0,2,3),keepdim=True))/(3*fit.std((0,2,3),keepdim=True).clamp_min(1e-6))).clamp(-1,1)


def run(_out,private,models,tasks,users,words,_roles,_prov,indices,_confirmed):
    OUT.mkdir(parents=True,exist_ok=True)
    _,_,calibration,history=tasks[-1]
    if args.calibration:
        history=calibration
    else:
        history=history[~np.isin(words[history],EN+ZH)]
    with np.load(SOURCE/'acc_private.npz') as data,np.load(CACHE/'reference_embeddings_private.npz') as ref:
        ordinal=data['ordinal'][indices]
        fit,refs=ref['indices'],ref['embeddings']
        fu,fw=data['user'][fit],data['word'][fit]
        raw=data['acc']
        folds=[]
        for word in sorted(np.unique(words[history])):
            q=history[(words[history]==word)&(ordinal[history]>=2)]
            r=np.array([[np.flatnonzero((words==word)&(users==uid)&(ordinal==i))[0] for i in (0,1)]
                        for uid in ev.USERS])
            assert not np.isin(q,r).any() and np.array_equal(np.unique(users[q]),ev.USERS)
            folds.append((int(word),r,q))
        reg=np.concatenate([r.ravel() for _,r,_ in folds])
        assert len(np.unique(reg))==len(reg)
        assert sum(len(q) for _,_,q in folds)==(133 if args.calibration else 427)
        fit_audio,mask=cycle.audio_targets(data,fit)
        audio,paired=registration_spectra(data,indices[reg])
    coverage=paired.reshape(len(folds),10,2).sum(2)
    write_json(OUT/'registration_audit_public.json',dict(words=len(folds),valid=int(paired.sum()),
              total=len(paired),episodes_with_both=int(np.sum(coverage==2)),
              episodes_with_one=int(np.sum(coverage==1)),episodes_without=int(np.sum(coverage==0)),
              query_pcm_reads=0))
    assert np.all(coverage>0)
    a=F.interpolate(torch.from_numpy(np.concatenate([raw[fit],raw[indices]]).reshape(-1,3,49,146)[:,:,:,4:-4]),
                    size=(40,32),mode='bilinear',align_corners=True)
    fit_b=F.interpolate(torch.from_numpy(fit_audio),size=(40,32),mode='bilinear',align_corners=True)
    reg_b=F.interpolate(torch.from_numpy(audio),size=(40,32),mode='bilinear',align_corners=True)
    for seed in args.seeds:
        destination=OUT/f'seed{seed}_public.json'
        if destination.is_file() and not args.pool_scores:
            continue
        cfg=[]
        baseline=training_spaces(private,'ACC',{key:z for key,z in models['ACC'].items() if key[1]==seed})
        for f_idx,held in enumerate(FOLDS):
            back=np.isin(fw,held)
            legal=~back&mask
            x,y=normalize(a,a[:len(fit)][legal]),normalize(reg_b,fit_b[legal])
            g,f=cycle.Generator(3,1),cycle.Generator(1,3)
            ck=torch.load(cycle.OUT/f's{seed}_f{f_idx}_w10_n200_private.pt',weights_only=True)
            g.load_state_dict(ck['G'])
            f.load_state_dict(ck['F'])
            z=cycle.embeddings(g,f,torch.cat((x[:len(fit)][back],x[len(fit):])),False)[0]
            fit_z=z[:back.sum()]
            loc,scale=fit_z.mean(0),fit_z.std(0).clip(1e-6)
            fit_z=ev.unit((fit_z-loc)/scale)
            shared_z=ev.unit((z[back.sum():]-loc)/scale)
            acc=models['ACC'][f_idx,seed]
            train=ev.unit(np.column_stack((refs[f_idx][back],.5*fit_z)))
            test=ev.unit(np.column_stack((acc,.5*shared_z)))
            shared=space(train,test,fu[back],fw[back])
            cfg.append((g,f,x[len(fit):],y,train,acc,loc,scale,fu[back],fw[back],shared))
        rows=[]
        for offset,(word,r,q) in enumerate(folds):
            file=OUT/f'word{word}_seed{seed}_public.json'
            private_scores=OUT/f'word{word}_seed{seed}_scores_private.npz'
            if file.is_file() and (not args.pool_scores or private_scores.is_file()):
                rows.extend(json.loads(file.read_text()))
                continue
            plain=make_scorer(baseline,{k:{} for k in baseline},r,'single')(q)
            shared={i:item[-1] for i,item in enumerate(cfg)}
            common=make_scorer(shared,{i:{} for i in shared},r,'single')(q)
            per_fold=[]
            for f_idx,(g,f,x,y,train,acc,loc,scale,tu,tw,_) in enumerate(cfg):
                cols=[]
                for j,uid in enumerate(ev.USERS):
                    reg_ids=np.arange(20*offset+2*j,20*offset+2*j+2)
                    keep=paired[reg_ids]
                    gg,_=personal.finetune(g,f,x[r[j][keep]],y[reg_ids[keep]],[seed,f_idx,int(uid)])
                    wanted=np.r_[r[j],q]
                    z=ev.unit((cycle.embeddings(gg,f,x[wanted],False)[0]-loc)/scale)
                    test=ev.unit(np.column_stack((acc[wanted],.5*z)))
                    _,v,_,anchor=space(train,test,tu,tw)
                    prototype=ev.unit(ev.unit(v[:2].mean(0))+anchor[j])
                    cols.append(v[2:]@prototype)
                per_fold.append(np.column_stack(cols))
            personalized=ev.margin(np.mean(per_fold,axis=0))
            if args.pool_scores:
                temporary=private_scores.with_suffix('.tmp.npz')
                np.savez_compressed(temporary,queries=indices[q],query_users=users[q],
                                    ACC=plain,shared=common,personal=personalized)
                temporary.replace(private_scores)
            new=[]
            for arm,scores in [('ACC',plain),('shared',common),('personal',personalized)]:
                for j,uid in enumerate(ev.USERS):
                    metrics=independent_metrics(users[q]==uid,scores[:,j],0)
                    new.append(dict(arm=arm,user=int(uid),seed=seed,word=word,queries=len(q),
                                    EER=metrics['EER'],AUC=metrics['AUC']))
            write_json(file,new)
            rows.extend(new)
            print('completed seed, word, queries',seed,word,len(q),flush=True)
        write_json(destination,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',choices=ev.SEEDS,default=[42])
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--pool-scores',action='store_true')
    p.add_argument('--calibration',action='store_true')
    args=p.parse_args()
    if args.calibration:
        OUT=OUT/'calibration'
        args.pool_scores=True
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        ev.run(coverage_confirmation=True,coverage_runner=run)
