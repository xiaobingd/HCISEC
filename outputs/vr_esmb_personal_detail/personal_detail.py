import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_drop import GeneratorAccToAudio, GeneratorAudioToAcc, DiscriminatorAcc, DiscriminatorAudio
from tools import compute_gradient_penalty

root=Path(__file__).resolve().parent
output=root/'personal_detail'
output.mkdir(exist_ok=True)
device=torch.device('cuda')
torch.set_num_threads(3)
name='vr_esmb_fullband_audio_200epoch'
data=torch.load(root/'gpu_inputs.pt',map_location='cpu',weights_only=True)
saved=torch.load(root/'checkpoints'/name/'pilot_4500.pt',map_location='cpu',weights_only=True)
assert saved['step']==4500
x,y=data['x'].to(device),data['y'].to(device)
fit=data['train'].numpy()
owner_words=np.array([int(v.split('_')[1]) for v in data['ids']])
with np.load(root/'acc_roles.npz') as p:
    ax=torch.tensor(p['x'].astype('float32'),device=device)
    u,w,r=p['ids'].T
assert np.all((r[u==1]==5)) and set(np.unique(r[u!=1]))=={1,3,5}
neg_fit=[np.flatnonzero((u!=1)&(r==1)&(w==j)) for j in range(40)]
assert all(len(v)>0 for v in neg_fit)
cal=(u!=1)&(r==3)
query=r==5
query_owner=u[query]==1
assert query_owner.sum()==40 and (~query_owner).sum()==360
def build():
    g=GeneratorAccToAudio(3,64,1).to(device)
    f=GeneratorAudioToAcc(1,64,3).to(device)
    da=DiscriminatorAudio(input_dim=1,base=64,n_scales=1,use_spectral_norm=True).to(device)
    dx=DiscriminatorAcc(input_dim=3,base=64,n_scales=1,use_spectral_norm=True).to(device)
    for key,net in zip(('G','F','DA','DX'),(g,f,da,dx)):
        net.load_state_dict(saved[key])
    op=torch.optim.Adam([*g.parameters(),*f.parameters()],lr=1e-4,betas=(.5,.999))
    dop=torch.optim.Adam([*da.parameters(),*dx.parameters()],lr=2e-4,betas=(.5,.999))
    op.load_state_dict(saved['optimizer'])
    dop.load_state_dict(saved['critic_optimizer'])
    for opt in (op,dop):
        for group in opt.param_groups:
            group['lr']*=.5
    return g,f,da,dx,op,dop
def reduce(z):
    return z.flatten(1).mean(1)
def detail(a,b):
    return F.l1_loss(a.diff(dim=-1),b.diff(dim=-1))+F.l1_loss(a.diff(dim=-2),b.diff(dim=-2))
@torch.inference_mode()
def evaluate(g,f):
    from sklearn.metrics import roc_curve,roc_auc_score
    g.eval(); f.eval()
    target=y[~fit]
    inp=x[~fit]
    pred=torch.cat([g(v) for v in inp.split(8)])
    rec=torch.cat([f(v) for v in pred.split(8)])
    distances=torch.cat([reduce((f(g(v))-v).abs()) for v in ax.split(8)]).cpu().numpy()
    scores=-distances
    cut=np.nextafter(np.quantile(scores[cal],.95,method='higher'),np.inf)
    z=scores[query]
    fa=int((z[~query_owner]>=cut).sum())
    fr=int((z[query_owner]<cut).sum())
    fpr,tpr,_=roc_curve(query_owner,z)
    i=np.argmin(abs(fpr+tpr-1))
    m=dict(audio_l1=float(F.l1_loss(pred,target)),audio_detail=float(detail(pred,target)),
           cycle_l1=float(F.l1_loss(rec,inp)),cycle_detail=float(detail(rec,inp)),
           genuine_residual=float(distances[query][query_owner].mean()),
           impostor_residual=float(distances[query][~query_owner].mean()),
           far=fa/360,frr=fr/40,hter=(fa/360+fr/40)/2,eer=float((fpr[i]+1-tpr[i])/2),
           auc=float(roc_auc_score(query_owner,z)),false_accept=fa,false_reject=fr,
           genuine=40,impostor=360,cal_impostors=int(cal.sum()),generation_holdout=len(inp))
    return m,pred[:3,0].cpu().numpy(),rec[:3,2].cpu().numpy()
results={}
images={}
for arm in ('epoch150','control','detail','detail_rank'):
    g,f,da,dx,op,dop=build()
    if arm!='epoch150':
        torch.set_rng_state(saved['torch_rng'])
        if 'cuda_rng' in saved: torch.cuda.set_rng_state(saved['cuda_rng'])
        rng=np.random.default_rng()
        rng.bit_generator.state=saved['sampler_state']
        nrng=np.random.default_rng(2026)
        for step in range(150):
            j=step%30
            if j==0: order=rng.permutation(np.flatnonzero(fit))
            ix=order[4*j:4*(j+1)]
            a,b=x[ix],y[ix]
            ab,ba=g(a),f(b)
            dop.zero_grad()
            loss_d=da(ab.detach()).mean()-da(b).mean()+dx(ba.detach()).mean()-dx(a).mean()
            for critic,real,fake in ((da,b,ab),(dx,a,ba)):
                loss_d+=10*compute_gradient_penalty(critic,real,fake,device)
            loss_d.backward();dop.step()
            op.zero_grad()
            ca,cb=f(ab),g(ba)
            loss=10*(F.l1_loss(ab,b)+F.l1_loss(ba,a)+F.l1_loss(ca,a)+F.l1_loss(cb,b))-da(ab).mean()-dx(ba).mean()
            if arm in ('detail','detail_rank'):
                loss+=2*(detail(ab,b)+detail(ca,a))
            if arm=='detail_rank':
                n=ax[[nrng.choice(neg_fit[k]) for k in owner_words[ix]]]
                pos=reduce((ca-a).abs())
                neg=reduce((f(g(n))-n).abs())
                loss+=5*F.relu(.04+pos-neg).mean()
            loss.backward();op.step()
            if (step+1)%30==0:print(arm,step+1,float(loss.detach()),flush=True)
        torch.save(dict(G=g.state_dict(),F=f.state_dict()),output/(arm+'.pt'))
    results[arm],pa,pc=evaluate(g,f)
    images[arm]=(pa,pc)
    (output/'metrics.json').write_text(json.dumps(results,indent=2))
    print(arm,results[arm],flush=True)
    del g,f,da,dx,op,dop
fig,axes=plt.subplots(4,5,figsize=(14,8),layout='constrained')
for j in range(2):
    for col,arm in enumerate(('measured',*images)):
        a,b=(y[~fit][j,0].cpu().numpy(),x[~fit][j,2].cpu().numpy()) if arm=='measured' else (images[arm][0][j],images[arm][1][j])
        for k,v in enumerate((a,b)):
            ax=axes[2*j+k,col]
            lo,hi=(0,8000) if k==0 else (100,400)
            im=ax.imshow(v,vmin=-1,vmax=1,cmap='magma',origin='lower',aspect='auto',interpolation='nearest',extent=[.09,.71,lo,hi])
            if j==0 and k==0:ax.set_title(arm)
            if col==0:ax.set_ylabel(f'Clip {j+1} '+('Audio' if k==0 else 'ACC Z')+' (Hz)')
            if j==1 and k==1:ax.set_xlabel('Time (s)')
fig.colorbar(im,ax=axes,label='Training-scaled log magnitude')
fig.savefig(output/'heldout_private.png',dpi=155)

