from pathlib import Path
s=Path('split41.py').read_text().replace("Path('split41')","Path('split41b')").replace("arms=['id','dual','audio','wrong']","arms=['wordmean','wordcode']").replace("if arm in ('audio','wrong'):","if arm in arms:").replace("        target=torch.tensor(Y[donor] if arm=='wrong' else Y,dtype=torch.float32)", """        words=np.unique(w[valid])
        proto=np.stack([np.mean([Y[valid&(u==i)&(w==j)].mean(0) for i in USERS],0) for j in words])
        order=np.arange(8)
        if arm=='wordcode':
            while (order==np.arange(8)).any():order=rng.permutation(8)
        target=torch.zeros(len(u),39)
        for j,k in zip(words,order):target[w==j]=torch.tensor(proto[k],dtype=torch.float32)""")
exec(s)
