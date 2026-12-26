from pathlib import Path
s=Path('scoring.py').read_text()
s=s.replace("for owner in range(1,11):","for claimant in range(1,11):\n        owner=claimant%10+1")
s=s.replace("def scale(a):return", "ind=np.flatnonzero(fit&(u==claimant))\n        def scale(a):return")
s=s.replace("scores.npy","swap.npy").replace("metrics.json","swap.json")
exec(s)
