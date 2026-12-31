import subprocess as sp,sys,time,os,json,fcntl
from pathlib import Path
p=Path('stage77')
lock=open(p/'queue.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ.update(MALLOC_ARENA_MAX='2',CUDA_VISIBLE_DEVICES='')
def run(*args):
 for _ in range(3):
  if sp.call([sys.executable,'-u',*args])==0:return
  time.sleep(30)
 raise RuntimeError(args)
pid=sys.argv[1]
while Path('/proc/'+pid+'/cmdline').exists() and b'train77.py' in Path('/proc/'+pid+'/cmdline').read_bytes():time.sleep(30)
results={}
for tag,n in [('T0',300),('T1',6000),('T2',6500),('T3',6000)]:
 if tag!='T0' and not (p/tag/f'c{n}.pt').exists():run('train77.py',tag)
 path=p/tag/f'res{n}.json'
 if not path.exists():run('eval77.py',str(n),tag)
 results[tag]=json.loads(path.read_text())
 (p/'results.json').write_text(json.dumps(results,allow_nan=False))
print('FINISHED')
