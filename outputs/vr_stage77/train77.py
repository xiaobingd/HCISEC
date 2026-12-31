from pathlib import Path
import os,sys,shutil
tag=sys.argv[1]
end={'T1':6000,'T2':6500,'T3':6000}[tag]
folder=Path('stage77')/tag
folder.mkdir(parents=True,exist_ok=True)
resume=folder/'T8_1.resume'
if not resume.exists() and tag!='T1':
    origin=Path('stage77/T1' if tag=='T2' else 't8_steps52')/'T8_1.resume'
    shutil.copyfile(origin,resume)
os.environ['END_STEP']=str(end)
pilot=Path('pilot52.py').read_text().split('exec(src)')[0]
pilot=pilot.replace("p=Path('t8_steps52')","p=folder").replace("if not (p/'T8_1.resume').exists():","if False:").replace('assert end in (600,1200,3000)','assert end in (6000,6500)')
exec(pilot)
src=src.replace('        begin=time.time()',"""        print('start',tag,start,flush=True)
        if tag=='T2':
            assert start>6000
            for optimizer in [op,dop]:
                for group in optimizer.param_groups:group['lr']=2.5e-5 if optimizer is op else 5e-5
        begin=time.time()""")
if tag=='T1':
    src=src.replace('.5*detail(ab,b)','(.5 if step>3000 else 0)*detail(ab,b)')
    src=src[:src.index('            # identical extra')]+src[src.index('            assert torch.isfinite(loss)'):]
    src=src.replace('del ab,ba,alt,altc,rec,yy,negcycle,anchor,positive,ld','del ab,ba,rec,ld')
    src=src[:src.index('                print(owner,arm,step')]+"""                print(tag,step,float(loss.detach()),round(time.time()-begin,1),flush=True)
            if step in [300,600,1200,3000]:
                torch.save(dict(g=g.state_dict(),f=f.state_dict(),bounds=limits),p/f'c{step}.pt')
"""+src[src.index('            if step%10==0:'):]
elif tag=='T2':
    src=src.replace('step/50','(step-6000)/50')
exec(src)
