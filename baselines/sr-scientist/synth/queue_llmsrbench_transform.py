"""Continue the authorized four-condition benchmark after the Synth run releases GPUs."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
import datetime,fcntl,json,os,subprocess,time
from pathlib import Path
R=Path(('@SYMGRAFT_RUNTIME_ROOT@/runs/llmsrbench-base-step80-v7-20260930'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
PY=R.parents[1]/'envs/train/bin/python'
def state(phase,**kw):
 p=R/'transform-queue-status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw),indent=2));tmp.replace(p)
with (R/'transform-queue.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state('WAITING_FOR_SYNTH')
 while not (R/'comparison-synth.json').exists():
  status=json.loads((R/'status.json').read_text())
  if status.get('state')=='FAILED':state('BLOCKED_BY_SYNTH_FAILURE',error=status.get('error'));raise SystemExit(1)
  time.sleep(30)
 result=json.loads((R/'comparison-synth.json').read_text())
 assert len(result)==4 and all(v['completed']==129 for v in result.values())
 state('WAITING_FOR_GPU_RELEASE')
 for attempt in range(120):
  used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
  with (R/'evaluation.lock').open('a') as check:
   try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB);available=True
   except BlockingIOError:available=False
  if available and len(used)==8 and all(int(x)<1024 for x in used):break
  time.sleep(5)
 else:state('FAILED',error='Synth finished but evaluation lock or GPUs remained occupied');raise SystemExit(1)
 env=os.environ.copy();env['PYTHONPATH']=str(R/'dependencies')+':'+env.get('PYTHONPATH','');env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
 with (R/'pipeline-transform.log').open('a') as log:
  p=subprocess.Popen([str(PY),str(R/'source/run_llmsrbench_four_groups.py'),'--dataset','transform'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  state('RUNNING',child_pid=p.pid);code=p.wait()
 state('COMPLETED' if code==0 else 'FAILED',returncode=code)
