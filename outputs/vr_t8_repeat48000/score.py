"""Score a complete T8 arm with ACC queries only. Use registration-generated means."""
import sys,subprocess
from pathlib import Path
import torch,numpy as np
from train import Forward2D, GeneratorAudioToAcc, device
root=Path(__file__).resolve().parent
def read(i):
    with np.load(root/'inputs48000'/f'private{i}.npz') as d:
        return d['x'],d['w'],d['r']
def scale(b,lo,hi):
    b=torch.as_tensor(b,device=device,dtype=torch.float32)/127.5-1
    return (2*(b-lo)/(hi-lo)-1).clamp(-1,1),b
@torch.inference_mode()
def evaluate(arm):
    g=Forward2D().to(device).eval()
    f=GeneratorAudioToAcc(1,64,3,upsample='resize').to(device).eval()
    size=4 if device=='cpu' else 32
    out=[]
    check=np.load(root.parent/'vr_complement_gate'/'private.npz')
    for owner in range(1,11):
        state=torch.load(root/f'{arm}_{owner}.pt',map_location='cpu',weights_only=True)
        assert state['steps']==300 and arm==('shift' if state['wrong'] else 'paired')+str(state['seed'])
        g.load_state_dict(state['g']); f.load_state_dict(state['f'])
        lo,hi=state['bounds'].tolist()
        x,w,r=read(owner)
        reg=r<3
        assert np.bincount(w[reg],minlength=40).min()>=2
        tx,_=scale(x[reg],lo,hi)
        z=torch.cat([g(b) for b in tx.split(size)])
        tw=torch.as_tensor(w[reg],device=device)
        ref=torch.stack([z[tw==j].mean(0) for j in range(40)])
        scores=[]
        offset=0
        for i in range(1,11):
            x,w,r=read(i)
            sl=slice(offset,offset+len(w))
            assert np.all(check['u'][sl]==i) and np.array_equal(w,check['w'][sl]) and np.array_equal(r,check['r'][sl])
            offset+=len(w)
            row=np.zeros((len(w),2),dtype=np.float32)
            for j in range(0,len(w),size):
                b=slice(j,j+size)
                a,raw=scale(x[b],lo,hi)
                audio=g(a)
                cyc=(f(audio)+1)*.5*(hi-lo)+lo
                err_a=(audio-ref[torch.as_tensor(w[b],device=device)]).abs().mean((1,2,3))
                err_c=(cyc-raw).abs().mean((1,2,3))
                row[b]=-torch.stack([err_a,err_c],1).cpu().numpy()
            scores.append(row)
        out.append(np.concatenate(scores))
        print('scored',arm,owner,flush=True)
    res=np.stack(out)
    assert res.shape==(10,3199,2) and np.isfinite(res).all()
    temp=root/(arm+'_tmp.npy')
    np.save(temp,res)
    temp.replace(root/(arm+'_private.npy'))
if __name__=='__main__':
    name=sys.argv[1]
    if not (root/(name+'_private.npy')).exists():evaluate(name)
    subprocess.run([sys.executable,str(root/'robust.py'),name],check=True)
