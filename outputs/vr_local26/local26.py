from pathlib import Path
import sys
s=Path('score.py').read_text().split('    assert res.shape')[0]
s=s.replace("root/f'{arm}_{owner}.pt'","root.parent/'vr_generated_template'/f'T8_{owner}.pt'")
s=s[:s.index("        assert state")] + s[s.index("        g.load"):]
s=s.replace('        scores=[]','''        pool=lambda v:torch.nn.functional.adaptive_avg_pool2d(v,(8,8)).mean(1).flatten(1)
        def weight(v):
            sd=torch.stack([pool(v[tw==k]).std(0) for k in range(40)])
            pop=sd.mean(0)+1e-6
            return (pop/(.75*pop+.25*sd)).clamp(.5,1.3)
        wa=weight(z)
        wc=weight(torch.cat([f(b) for b in z.split(size)])-tx)
        scores=[]''').replace('len(w),2','len(w),258')
s=s[:s.index('                err_a')]+'''                word=torch.as_tensor(w[b],device=device).long()
                aa=(audio-ref[word]).abs()
                cc=(cyc-raw).abs()
                h,k=pool(aa),pool(cc)
                row[b]=-torch.cat([aa.mean((1,2,3))[:,None],cc.mean((1,2,3))[:,None],h,k,h*wa[word],k*wc[word]],1).cpu().numpy()
            scores.append(row)
        v=np.concatenate(scores)
        diff=np.abs(v[:,:2]-check['T8'][owner-1,:,2:4])
        print(owner,diff.max(),flush=True)
        assert diff.max()<1e-4
        out.append(v)
    v=np.stack(out)
    for name,j in [('loc26',2),('rel26',130)]:
        np.save(root/(name+'_private.npy'),np.concatenate([v[:,:,:2],v[:,:,j:j+128]],2))
evaluate('T8')
'''
exec(s)
b=Path('robust.py').read_text().replace("D[k].shape==D['paired42'].shape","D[k].shape==(10,3199,130)")
sys.argv=['audit','loc26','rel26']
exec(b)