"""One durable campaign identity gate and cross-process numerical/engine file leases."""
from pathlib import Path
from contextlib import contextmanager
import asyncio,fcntl,json,os,time,shutil
C=Path(os.environ['ABLATION_CAMPAIGN']);ARM=os.environ['ABLATION_ARM']
def atomic(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with q.open('w')as f:json.dump(d,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 q.replace(p)
@contextmanager
def transaction():
 with(C/'resource/identity.lock').open('a')as f:
  fcntl.flock(f,fcntl.LOCK_EX);p=C/'resource/identity-registry.json';x=json.loads(p.read_text());yield x
class SharedSlots:
 def __init__(self,kind,limit):self.folder=C/'resource/leases'/kind;self.limit=limit;self.semaphore=asyncio.Semaphore(limit);self.counter=0
 async def __aenter__(self):
  await self.semaphore.acquire();self.counter+=1;start=(os.getpid()+self.counter)%self.limit
  try:
   while True:
    for i in range(self.limit):
     p=self.folder/f'{(start+i)%self.limit:03d}.lock';f=p.open('a+')
     try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:f.close();continue
     f.seek(0);f.truncate();json.dump(dict(pid=os.getpid(),arm=ARM,epoch=time.time()),f);f.flush()
     # Every context runs in its own asyncio Task, including nested different slot classes.
     task=asyncio.current_task();held=getattr(task,'_campaign_leases',{});held.setdefault(id(self),[]).append(f);task._campaign_leases=held;return self
    await asyncio.sleep(.2)
  except BaseException:self.semaphore.release();raise
 async def __aexit__(self,*args):
  task=asyncio.current_task();f=task._campaign_leases[id(self)].pop();fcntl.flock(f,fcntl.LOCK_UN);f.close();self.semaphore.release()
class Identity:
 def __init__(self,task,home):self.key=ARM+':'+task['task_id'];self.home=Path(home);self.acquired=False
 async def __aenter__(self):
  while True:
   changed=False
   with transaction()as x:
    row=x['identities'][self.key];assert row['phase']=='QUEUED','No replay of an already admitted identity'
    active=sum(v['phase']in ['ACTIVE','ISOLATED']for v in x['identities'].values());free=x['limit']-active
    candidates=sorted((v['rank'],k)for k,v in x['identities'].items()if v['phase']=='QUEUED')
    allowed={k for _,k in candidates[:max(0,free)]}
    if self.key in allowed and shutil.disk_usage(C).free>=512*1024**3:
     row.update(phase='ACTIVE',pid=os.getpid(),admitted_epoch=time.time());assert active+1<=x["limit"];atomic(C/'resource/identity-registry.json',x);changed=True
   if changed:self.acquired=True;return self
   await asyncio.sleep(2)
 async def __aexit__(self,typ,value,tb):
  legal=False;s=None
  if typ is None:
   try:
    s=json.loads((self.home/'state.json').read_text());r=s['round'];v=json.loads((self.home/f'round-{r:02d}/summary.json').read_text());legal=(s['stopped']or r==40)and v['outer_round']==r
   except(FileNotFoundError,KeyError,ValueError):pass
  with transaction()as x:
   row=x['identities'][self.key];assert row['phase']=='ACTIVE';row.update(phase='COMPLETE'if legal else'ISOLATED',finished_epoch=time.time(),error=repr(value)if value else None)
   if legal:row.update(round=s['round'],native_stopped=s['stopped'])
   atomic(C/'resource/identity-registry.json',x)
  if typ is None and not legal:raise RuntimeError('Identity exited without a lawful native terminal; slot retained')
