"""Frozen, offline Stage A mechanism audit for the three predeclared owners."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import run_all40_mei_identity_cycle as mei

OWNERS = (1, 2, 3)
OUT = mei.base.replay.ROOT / 'outputs/vr261207_personal_cycle_response'


def summarize(errors, source):
    means = errors.mean(axis=1)
    rival = means[:, np.arange(3) != source]
    own = means[:, source]
    wins = own[:, None] == means.min(axis=1, keepdims=True)
    top = (wins[:, 0] / (means == means.min(axis=1, keepdims=True)).sum(1)).mean()
    return dict(columns=means.mean(0).tolist(), delta=float((rival.mean(1)-own).mean()),
                nearest_delta=float((rival.min(1)-own).mean()), top1=float(top),
                per_word_delta=(rival.mean(1)-own).tolist())


@torch.inference_mode()
def main():
    base = mei.base
    ids, _, _, enroll, cal, query = base.protocol()
    data = base.replay.DATA
    with np.load(data/'mapping_44100/consistent_timebase/aligned_intervals_private.npz') as meta:
        rows = {s:i for i,s in enumerate(meta['sample_id'])}
        assert len(rows)==len(ids)==3200
        intervals = meta['audio_frame_bounds'][[rows[s] for s in ids]]
        times = meta['imu_host_bounds_s'][[rows[s] for s in ids]]
    for windows in (intervals,times):
        windows = windows.reshape(10,40,8,2)
        assert (windows[...,1]>windows[...,0]).all()
        assert (windows[:,:,1:,0]>=windows[:,:,:-1,1]).all()
    raw = mei.three_axis_acc(ids)
    reference = raw[enroll.ravel()].std((0,2,3),unbiased=False)[None,:,None,None]
    assert (reference>0).all()
    with np.load(mei.OUT/'enrollment_private.npz') as pack:
        np.testing.assert_array_equal(pack['acc'][:3],raw[enroll[:3]].numpy())
        sounds = torch.from_numpy(pack['audio'][:3])
    models = []
    model_audit = []
    for k in OWNERS:
        path = mei.OUT / f'u{k:02}_mei_private.pt'
        state = torch.load(path,map_location='cpu',weights_only=True)
        assert (state['owner'],state['steps'],state['method'])==(k,2800,'mei')
        g,f = mei.Generator(3,1).eval(),mei.Generator(1,3).eval()
        g.load_state_dict(state['G']);f.load_state_dict(state['F'])
        acc = raw[enroll[k-1].ravel()]; sound=sounds[k-1]
        scale=3*sound.std(unbiased=False)
        assert scale>0
        models.append((g,f,acc.mean((0,2,3),keepdim=True),3*acc.std((0,2,3),unbiased=False,keepdim=True),sound.mean(),scale))
        model_audit.append(dict(owner=k,steps=2800,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    def normalize(x, mean, scale):
        value=(x-mean)/scale
        assert torch.isfinite(value).all()
        return value.clamp(-1,1),float((value.abs()>1).float().mean())

    def decode(a,x):
        columns=[]; shape=[]; saturation=[]; axes=[]
        for _,f,m,s,am,ast in models:
            z,clip=normalize(a,am,ast)
            out=torch.cat([f(v) for v in z.split(32)])*s+m
            diff=(x-out)/reference
            assert torch.isfinite(diff).all()
            columns.append(diff.abs().mean((1,2,3)).numpy());saturation.append(clip)
            centered=diff-diff.mean((2,3),keepdim=True)
            shape.append(centered.abs().mean((1,2,3)).numpy())
            axes.append(diff.abs().mean((0,2,3)).tolist())
        return np.column_stack(columns),np.column_stack(shape),saturation,axes

    def generate(k,x):
        g,_,m,s,am,ast=models[k]
        z,clip=normalize(x,m,s)
        pred=torch.cat([g(v) for v in z.split(32)])
        return pred*ast+am,dict(acc_input_clipped=clip,audio_output_near_limit=float((pred.abs()>=.99).float().mean()))

    OUT.mkdir(parents=True,exist_ok=True)
    results={}
    for name,ix,repeats in [('calibration',cal,2),('historical',query,3)]:
        cells=ix.reshape(10,40,repeats)
        block=dict(real=[],swapped=[],other_audio=[],predicted_oracle=[],claimed=[],controls=[],scales=[])
        all_real=[]
        # The offline real-Audio branch is separate from the ACC-only calls below.
        for i in range(3):
            waves=mei.registration.enrollment_waveforms(ids[cells[i].ravel()])
            all_real.append(torch.from_numpy(np.stack([mei.mei_audio(w) for w in waves])[:,None]))
        for i in range(3):
            x=raw[cells[i].ravel()]
            a=all_real[i]
            swapped=torch.roll(a.reshape(40,repeats,1,40,32),1,1).flatten(0,1)
            for key,value in [('real',a),('swapped',swapped),('other_audio',all_real[(i+1)%3])]:
                e,shape,clip,axes=decode(value,x)
                block[key].append(dict(summary=summarize(e.reshape(40,repeats,3),i),
                                       shape=summarize(shape.reshape(40,repeats,3),i),clip=clip,axis_errors=axes))
            templates=raw[enroll[i]].mean(1)
            controls = [templates.repeat_interleave(repeats,0),raw[enroll[i].ravel()].mean(0)]
            block['controls'].append([float(((x-p)/reference).abs().mean()) for p in controls])
        for claimant in range(3):
            rows=[]
            for i in range(10):
                x=raw[cells[i].ravel()]; predicted,saturation=generate(claimant,x)
                e,shape,clip,axes=decode(predicted,x)
                summ=summarize(e.reshape(40,repeats,3),claimant)
                rows.append(summ)
                if claimant==i:
                    block['predicted_oracle'].append(dict(summary=summ,shape=summarize(shape.reshape(40,repeats,3),i),
                                                          clip=clip,axis_errors=axes,saturation=saturation))
            block['claimed'].append(rows)
        results[name]=block
        base.replay.write(OUT/'stage_a_results_public.json',dict(models=model_audit,results=results))
        print(name, {k:[round(v['summary']['delta'],5) for v in block[k]] for k in ('real','swapped','other_audio','predicted_oracle')},flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        main()
