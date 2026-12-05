"""Record numeric optimizer calls without altering arguments/results/randomness."""
import functools,json,os,time,atexit,threading
ACTIVE=False

def activate():
 global ACTIVE
 if ACTIVE or not os.environ.get('SR_BASELINE_COST_DIR'):return
 ACTIVE=True
 import scipy.optimize,scipy.linalg,numpy.linalg
 aggregate=os.environ.get('SR_BASELINE_COST_MODE')=='aggregate'
 totals={};lock=threading.Lock()
 def reset_after_fork():
  nonlocal lock
  totals.clear();lock=threading.Lock()
 if aggregate and hasattr(os,'register_at_fork'):os.register_at_fork(after_in_child=reset_after_fork)
 def flush():
  if not aggregate:return
  with lock:
   rows=list(totals.values());totals.clear()
  if not rows:return
  fd=os.open(os.path.join(os.environ['SR_BASELINE_COST_DIR'],'numerical-cost-events.jsonl'),os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
  try:os.write(fd,(''.join(json.dumps(r)+'\n' for r in rows)).encode())
  finally:os.close(fd)
 if aggregate:atexit.register(flush)
 def wrap(module,name):
  fn=getattr(module,name,None)
  if fn is None or getattr(fn,'_sr_cost_wrapped',False):return
  @functools.wraps(fn)
  def measured(*args,**kw):
   start=time.perf_counter();cpu=time.process_time();valid=False
   try:r=fn(*args,**kw);valid=True;return r
   finally:
    row=dict(kind=module.__name__+'.'+name,pid=os.getpid(),duration_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,call_returned=valid,finished_epoch=time.time(),timing='inclusive; nested optimizers may overlap')
    if aggregate:
     # Keep accurate totals without millions of open/write/close operations.
     with lock:
      key=(os.getpid(),row['kind']);t=totals.setdefault(key,dict(kind=row['kind'],pid=os.getpid(),duration_seconds=0.,cpu_seconds=0.,count=0,failed_count=0,timing=row['timing']))
      t['duration_seconds']+=row['duration_seconds'];t['cpu_seconds']+=row['cpu_seconds'];t['count']+=1;t['failed_count']+=not valid;t['finished_epoch']=row['finished_epoch'];due=t['count']>=10000
     if due:flush()
    else:
     fd=os.open(os.path.join(os.environ['SR_BASELINE_COST_DIR'],'numerical-cost-events.jsonl'),os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
     try:os.write(fd,(json.dumps(row)+'\n').encode())
     finally:os.close(fd)
  measured._sr_cost_wrapped=True;setattr(module,name,measured)
 for name in ['minimize','minimize_scalar','least_squares','differential_evolution','dual_annealing','curve_fit']:wrap(scipy.optimize,name)
 for module in [scipy.linalg,numpy.linalg]:wrap(module,'lstsq')
