from pathlib import Path
src=Path('pair37.py').read_text().split('        torch.manual_seed')[0].replace('if dest.exists():continue','if arm=="base":continue')
exec(src+"""
        scores=a[J]@a[J].transpose(0,2,1)
        def take(z,k):
            return np.take_along_axis(z,k.numpy()[...,None],2)[...,0][keep]
        print('DD',arm,keep.sum(),take(scores,p).mean(),take(scores,r).mean(),(take(scores,r)>=np.where(neg,scores,-np.inf).max(2)[keep]).mean(),take(distance(y),r).mean(),flush=True)
""")