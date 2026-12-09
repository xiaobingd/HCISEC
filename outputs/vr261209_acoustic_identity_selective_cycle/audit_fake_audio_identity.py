import json
import numpy as np
import torch
from torch.nn import functional as F
from validate_audio_teacher import ROOT,OUT,CK,mei,model,readout
from threadpoolctl import threadpool_limits

def main():
    teacher_result=json.loads((OUT/'teacher_fold3_public.json').read_text())
    a,b=(teacher_result[k]['summary'] for k in ('A1','ACC'))
    if not (a['EER']<b['EER'] and a['margin']>0):
        print('A1 gate not met',flush=True)
        return
    ids,u,w,r,c,_=mei.base.protocol()
    raw=mei.three_axis_acc(ids)
    waves=mei.registration.enrollment_waveforms(ids[r.ravel()])
    real=torch.from_numpy(np.stack([mei.mei_audio(v) for v in waves])[:,None])
    ck=torch.load(CK/'audio_fold3_private.pt',weights_only=True)
    net=model(1).eval()
    net.load_state_dict(ck['model'])
    def encode(x):
        return readout(net,x,ck['mean'],ck['sd'])
    templates=F.normalize(encode(real).reshape(10,40,3,192)[:,:,ck['keep']].mean(2),dim=-1)
    scores=np.empty((len(c),10))
    per=[]
    matrices=[]
    for j in range(10):
        uid=j+1
        preferred=mei.OUT.parent/'ten_user_repeat'/f'u{uid:02}_mei_private.pt'
        p=preferred if preferred.is_file() else mei.OUT/f'u{uid:02}_mei_private.pt'
        g=mei.Generator(3,1).eval().to(memory_format=torch.channels_last)
        m=torch.load(p,map_location='cpu',weights_only=True)
        assert m['owner']==uid and m['method']=='mei' and m['steps']==2800 and 'holdout_take' not in m
        g.load_state_dict(m['G'])
        own_audio=real.reshape(10,120,1,40,32)[j]
        own_acc=raw[r[j].ravel()]
        mu=own_audio.mean()
        scale=3*own_audio.std(unbiased=False)
        x=mei.acc_scale(raw[c],own_acc)
        with torch.inference_mode():
            f=torch.cat([g(v.contiguous(memory_format=torch.channels_last)) for v in x.split(32)])
            z=encode(f*scale+mu)
            similarities=torch.einsum('bd,vbd->bv',z,templates[:,w[c]])
        s=similarities[:,j].numpy()
        scores[:,j]=s
        truth=u[c]==uid
        by_word=np.array([s[truth&(w[c]==word)].mean()-s[~truth&(w[c]==word)].max() for word in range(40)])
        source_match=similarities[torch.arange(len(c)),u[c]-1].numpy()
        per.append(dict(user=uid,mean_genuine=float(s[truth].mean()),mean_impostor=float(s[~truth].mean()),
                        hard_margin=float(by_word.mean()),source_preferred_rate=float((source_match[~truth]>s[~truth]).mean()),
                        fake_std=float(f.std()),saturated=float((f.abs()>=.99).float().mean()),
                        **mei.base.replay.metrics(s,truth,float('inf'))))
        matrices.append([float(s[u[c]==person].mean()) for person in range(1,11)])
        print(uid,per[-1]['eer'],per[-1]['hard_margin'],flush=True)
    out=dict(pool='C, ACC only, full R generators, fold3 acoustic teacher',evaluation_audio_reads=0,
        matrix_source_by_claim=np.asarray(matrices).T.tolist(),per_user=per,
        macro={key:float(np.mean([row[key] for row in per])) for key in
               ('eer','auc','mean_genuine','mean_impostor','hard_margin','source_preferred_rate')})
    # The C-only mechanism audit has no operating threshold or reported FAR/FRR.
    for row in per:
        for key in list(row):
            if key not in ('user','eer','auc','mean_genuine','mean_impostor','hard_margin','source_preferred_rate','fake_std','saturated'):
                del row[key]
    (OUT/'fake_audio_identity_public.json').write_text(json.dumps(out,indent=2))
    print(out['macro'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        main()


