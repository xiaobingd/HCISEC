from pathlib import Path
p=Path('../vr_frequency8')
p.mkdir(exist_ok=True)
s=Path('train.py').read_text().replace("out/'inputs48000'","out.parent/'vr_t8_repeat48000'/'inputs48000'")
s=s.replace('        self.context=',"""        self.context=""").replace('        t=torch.arange(80)',"""        with torch.random.fork_rng(devices=[]):
            self.freq=nn.Sequential(nn.Linear(80,8,bias=False),nn.Linear(8,80,bias=False))
            nn.init.zeros_(self.freq[1].weight)
        t=torch.arange(80)""").replace('        t=h.mean','        h=h+self.freq(h.transpose(-1,-2)).transpose(-1,-2)\n        t=h.mean')
s=s.replace('[(43,False),(43,True),(44,False),(44,True),(42,True)]','[(42,False)]')
(p/'train.py').write_text(s)
(p/'score.py').write_text(Path('score.py').read_text().replace("root/'inputs48000'","root.parent/'vr_t8_repeat48000'/'inputs48000'").replace("str(root/'robust.py'),name","str(root/'robust.py'),'frequency42'").replace('if not (root/(name+','if not (root/(name+').replace('    subprocess.run','    (root/"frequency42_private.npy").write_bytes((root/(name+"_private.npy")).read_bytes())\n    subprocess.run'))
(p/'robust.py').write_text(Path('robust.py').read_text())
