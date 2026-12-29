from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
p=Path('t8_steps52')
p.mkdir(exist_ok=True)
src=Path('train.py').read_text()
src=src.replace('range(1,11)','[1]').replace("['T8','AE']:","['T8']:").replace("dst=out/", "dst=p/").replace('range(start,301)','range(start,3001)').replace('if step%25==0:', '''if step in (600,1200,3000):
                name=p/f'c{step}.pt'
                torch.save(dict(g=g.state_dict(),f=f.state_dict(),bounds=limits),name.with_suffix('.tmp'))
                name.with_suffix('.tmp').replace(name)
            if step%50==0:''')
import shutil,fcntl
lock=open(p/'lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if not (p/'T8_1.resume').exists():shutil.copyfile('T8_1.resume',p/'T8_1.resume')
src=src.replace("start=saved['step']+1","""start=saved['step']+1
            assert start>=301
            if start==301:
                orig=torch.load('T8_1.pt',map_location='cpu',weights_only=True)
                for key,net in [('g',g),('f',f)]:
                    assert all(torch.equal(v,orig[key][k]) for k,v in net.state_dict().items())
                assert torch.equal(limits,orig['bounds'])
                shutil.copyfile('T8_1.pt',p/'c300.pt')""")
src=src.replace('    X=scale(X)',"""    bounds=torch.load('T8_1.pt',map_location='cpu',weights_only=True)['bounds']
    print('limits',limits,bounds,(limits-bounds).abs().max())
    assert torch.allclose(limits,bounds,atol=1e-6)
    limits=bounds
    X=scale(X)""")
src=src.replace('del saved','del saved; import gc,ctypes; gc.collect();ctypes.CDLL(None).malloc_trim(0)').replace("shutil.copyfile('T8_1.pt',p/'c300.pt')","shutil.copyfile('T8_1.pt',p/'c300.pt');del orig")
src=src.replace('            rec=f(','''            dop.zero_grad(set_to_none=True)
            rec=f(''').replace('op.zero_grad()','op.zero_grad(set_to_none=True)').replace('loss.backward();op.step()', '''loss.backward();op.step()
            op.zero_grad(set_to_none=True)
            del ab,ba,alt,altc,rec,yy,negcycle,anchor,positive,ld,loss_old
'''.replace(',loss_old',''))
src=src.replace('        begin=time.time()', '''        from torch.utils.checkpoint import checkpoint as cp
        import functools
        for network in [f,g]:
            original=network.forward
            def wrap(*args,fn=original):
                return torch.cat([cp(fn,x.requires_grad_(),use_reentrant=True) if torch.is_grad_enabled() else fn(x) for x in args[0].split(1)])
            network.forward=wrap
        begin=time.time()''')
src=src.replace('            op.zero_grad(set_to_none=True)\n            dop','            for disc in (da,dx):disc.requires_grad_(False)\n            op.zero_grad(set_to_none=True)\n            dop').replace('            words=rng','            for disc in (da,dx):disc.requires_grad_(True)\n            words=rng')
end=int(os.environ['END_STEP'])
assert end in (600,1200,3000)
src=src.replace('range(start,3001)',f'range(start,{end+1})').replace('step%50','step%10').replace('if dst.exists():continue','if (p/f"c{end}.pt").exists():continue').replace("if step==start or step%10==0:", "if True:")
src=src[:src.index('            if step in (600,1200,3000):')]+src[src.index('            if step%10==0:'):]
src=src.replace("        torch.save(dict(g=g.state_dict(),f=f.state_dict(),bounds=limits),dst.with_suffix('.tmp'))","        dst=p/f'c{end}.pt'\n        torch.save(dict(g=g.state_dict(),f=f.state_dict(),bounds=limits),dst.with_suffix('.tmp'))")
exec(src)