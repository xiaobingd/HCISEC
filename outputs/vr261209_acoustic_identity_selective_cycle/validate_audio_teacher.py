from pathlib import Path
import json,sys,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

ROOT=Path(r'D:\Codex\HCISEC')
WORK=ROOT/'work/vr261209_acoustic_identity_selective_cycle'
OUT=ROOT/'outputs/vr261209_acoustic_identity_selective_cycle'
CK=ROOT/'checkpoints/vr261209_acoustic_identity_selective_cycle'
IPD=ROOT/'work/ipd_cyclegan_20261208'
sys.path[:0]=[str(IPD),str(ROOT/'experiments/acoustic_information_decomposition_20261203'),str(ROOT/'experiments/identity_kd')]
from frequency_teacher import FrequencyTeacher
from teacher import audit
import run_all40_mei_identity_cycle as mei

def model(ch):
    net=FrequencyTeacher()
    net.blocks[0][0]=nn.Conv2d(ch,32,3,stride=(1,2),padding=1)
    return net.to(memory_format=torch.channels_last)

def learn(x,keep,ch):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    net=model(ch)
    head=nn.Linear(192,10,bias=False)
    params=[*net.parameters(),*head.parameters()]
    opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=.01)
    ids=np.arange(1200).reshape(10,40,3)
    train=x[ids[:,:,keep].ravel()]
    mean=train.mean((0,2,3),keepdim=True)
    sd=train.std((0,2,3),keepdim=True,unbiased=False).clamp_min(1e-6)
    x=((x-mean)/sd).contiguous(memory_format=torch.channels_last)
    labels=torch.arange(10).repeat_interleave(4)
    targets=torch.arange(10).repeat(2)
    eye=torch.eye(40,dtype=torch.bool)
    pos=(labels[:,None]==labels)&~eye
    for step in range(1,1501):
        takes = keep if len(keep)==2 else sorted(rng.choice(keep,2,replace=False))
        batch=ids[:,rng.choice(40,2,replace=False)][:,:,takes].ravel()
        z=net(x[batch])
        logits=z@z.T/.1
        logp=logits-torch.logsumexp(logits.masked_fill(eye,-torch.inf),1,keepdim=True)
        l=F.cross_entropy(16*z@F.normalize(head.weight).T,labels)-.1*(logp*pos).sum(1).div(pos.sum(1)).mean()
        a=z.reshape(10,2,2,-1)
        pair=torch.einsum('uwd,vwd->wuv',a[:,:,0],a[:,:,1])
        l=l+.25*(F.cross_entropy(16*pair.reshape(20,10),targets)+
                  F.cross_entropy(16*pair.transpose(1,2).reshape(20,10),targets))
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
        opt.step()
        if step%250==0:
            print('A1',step,float(l.detach()),flush=True)
    return net.eval(),mean,sd

def readout(net,x,mean,sd):
    with torch.inference_mode():
        return torch.cat([net(((b-mean)/sd).contiguous(memory_format=torch.channels_last)) for b in x.split(32)])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    CK.mkdir(parents=True,exist_ok=True)
    ids,_,_,r,c,q=mei.base.protocol()
    assert r.shape==(10,40,3) and not np.intersect1d(r,np.r_[c,q]).size
    roots=[mei.OUT,mei.OUT.parent/'ten_user_repeat']
    checkpoints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for root in roots for p in root.glob('u*_mei_private.pt')}
    (OUT/'reuse_audit_public.json').write_text(json.dumps(dict(registered_windows=r.size,calibration=len(c),query=len(q),
        confirmed_local_mei_candidates=checkpoints,teacher_steps=1500,calibration_and_query_audio_reads=0),indent=2))
    keep=[0,1]
    held=2
    waves=mei.registration.enrollment_waveforms(ids[r.ravel()])
    x=torch.from_numpy(np.stack([mei.mei_audio(w) for w in waves])[:,None])
    assert x.shape==(1200,1,40,32)
    net,mean,sd=learn(x,keep,1)
    z=readout(net,x,mean,sd)
    torch.save(dict(model=net.state_dict(),mean=mean,sd=sd,held=held,keep=keep),CK/'audio_fold3_private.pt')
    ar=mei.three_axis_acc(ids)[r.ravel()]
    p=IPD/'fold3_frequency/CNN_private.pt'
    acc=torch.load(p,map_location='cpu',weights_only=True)
    assert acc['held']==held and list(acc['keep'])==keep
    av=model(3).eval()
    av.load_state_dict(acc['model'])
    az=readout(av,ar,acc['mean'],acc['sd'])
    def good(e):
        e=e.reshape(10,40,3,192)
        t=F.normalize(e[:,:,keep].mean(2),dim=-1)
        s=torch.einsum('uwd,vwd->uwv',e[:,:,held],t)
        return s.argmax(-1)==torch.arange(10)[:,None]
    audio,acc_good=good(z),good(az)
    result=dict(fold='third registration take held out',A1=audit(z,held,keep),
                ACC=audit(az,held,keep),acc_wrong=int((~acc_good).sum()),
                audio_correct_on_acc_wrong=int((audio&~acc_good).sum()))
    (OUT/'teacher_fold3_public.json').write_text(json.dumps(result,indent=2))
    print({k:v['summary'] if isinstance(v,dict) else v for k,v in result.items()},flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        main()


