import sys,shutil
from pathlib import Path
tag=sys.argv[2]
folder=Path('stage77')/tag
folder.mkdir(exist_ok=True)
if tag=='T0':shutil.copyfile('T8_1.pt',folder/'c300.pt')
source=Path('eval52.py').read_text().replace("p=Path('t8_steps52')","p=folder")
source=source.replace("                ref=torch.stack", """                import json
                def graderr(dim):
                    return float((reg.diff(dim=dim)-target.diff(dim=dim)).abs().mean())
                (p/f'quality{step}.json').write_text(json.dumps(dict(reg_audio_L1=float((reg-target).abs().mean()),frequency_gradient_L1=graderr(2),time_gradient_L1=graderr(3))))
                ref=torch.stack""")
source=source.replace("res={'step':step}","res=dict(step=step,tag=tag,**json.loads((p/f'quality{step}.json').read_text()))")
exec(source)
