from pathlib import Path
for k in (1,2):
 p=Path(f'matched_low_k{k}/extract.py')
 s=p.read_text()
 s=s[:s.index('shape=T.mean')] + s[s.index('with torch.inference_mode():'):]
 s=s.replace('T=torch.from_numpy(x)','del chunks\nT=torch.from_numpy(x)')
 compile(s,str(p),'exec')
 p.write_text(s)
p=Path('matched_low_k1/train.py')
orig=p.with_name('train_original.py')
assert not orig.exists()
orig.write_text(p.read_text())
