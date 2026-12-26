from pathlib import Path
s=Path('scoring.py').read_text()
s=s.replace("assert 'x[sub[key]]' in s", """assert 'x[sub[key]]' in s
s=s.replace('np.minimum(loc,limit)','np.minimum(loc,9.99)')""")
s=s.replace('metrics.json','balanced.json').replace("if not fn.exists():np.save(fn,cycle(K))","while not (folder/'metrics.json').exists():time.sleep(15)")
exec(s)
