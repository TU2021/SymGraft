"""Fresh method-native process; journals SDK wire and never retries a lost task."""
from pathlib import Path
import sys, os, json, time, runpy, resource, traceback
N=Path(sys.argv[1]);tid=sys.argv[2];M=json.loads((N/'manifest.json').read_text());out=N/'results/transform'/tid
assert not (out/'entry-start.json').exists(), 'Strict replay required for any existing task'
out.mkdir(parents=True,exist_ok=True)
start=time.time();(out/'entry-start.json').write_text(json.dumps({'epoch':start,'pid':os.getpid(),'task_id':tid}))
os.environ.update(NATIVE_WIRE_OUTPUT=str(out),NATIVE_RELAY_PORT=str(M['relay_port']))
import tempfile
short_tmp=(Path(os.environ.get('SYMGRAFT_TMPDIR', tempfile.gettempdir())) / 'sr-evosr');short_tmp.mkdir(exist_ok=True);os.environ['TMPDIR']=str(short_tmp);tempfile.tempdir=None
from native_transport import install
install()
try:
 if M['method']=='llmsr':
  sys.argv=[str(N/'source/llmsr_task.py'),'--run',str(N),'--method','llmsr','--task',tid]
  runpy.run_path(sys.argv[0],run_name='__main__')
 elif M['method']=='igsr':
  sys.argv=[str(N/'source/igsr_task.py'),'--method','IGSR','--root',M['native_adapter_root'],'--task',str(N/'public-tasks'/(tid+'.json')),'--out',str(out),'--profile','full','--relay-port',str(M['relay_port'])]
  runpy.run_path(sys.argv[0],run_name='__main__')
 else:
  sys.argv=[str(N/'source/evosr_task.py'),'--task',str(N/'public-tasks'/(tid+'.json')),'--out',str(out),'--max-fe','1000','--relay-port',str(M['relay_port'])]
  runpy.run_path(sys.argv[0],run_name='__main__')
except BaseException as e:
 (out/'entry-failure.json').write_text(json.dumps({'phase':'NEEDS_ACTION','error':repr(e),'traceback':traceback.format_exc(),'epoch':time.time(),'no_automatic_retry':True,'costs_retained':True},indent=2))
 raise
finally:
 u=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN)
 (out/'entry-process-cost.json').write_text(json.dumps({'started_epoch':start,'finished_epoch':time.time(),'wall_seconds':time.time()-start,'self_CPU_seconds':u.ru_utime+u.ru_stime,'exited_children_CPU_seconds':c.ru_utime+c.ru_stime,'overlaps_native_process_cost_not_additive':True,'shared_serving_CPU_GPU_not_method_billing':True},indent=2))
