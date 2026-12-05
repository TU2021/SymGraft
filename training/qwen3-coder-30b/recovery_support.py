import json,os,time,hashlib
from pathlib import Path
N=Path(os.environ['GR_RUN']);A=N/'resource';_DONE=False
def task_home(run,group,tid):return run/'synth'/group/tid
def faults(arm):return sorted((A/'needs-action').glob('*.json'))
def fault_path(arm,tid):
 p=A/'needs-action'/(tid+'.json');p.parent.mkdir(exist_ok=True);return p
def authorize_task_once(task,outer):
 p=A/'task-round-authorizations'/('%s-round-%02d.json'%(task['task_id'],outer));p.parent.mkdir(exist_ok=True)
 with p.open('x')as f:json.dump(dict(task=task['task_id'],outer=outer,epoch=time.time(),single_fresh_attempt=True,no_resampling=True),f)
def guard():
 global _DONE
 if _DONE:return
 assert json.loads((A/'prelaunch-verified.json').read_text())['phase']=='PASS'
 for name in ['execution-source-hashes.json','runtime-pins.json']:
  for path,h in json.loads((A/name).read_text()).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
 task=json.loads((N/'tasks-synth.json').read_text())[0];root=Path(os.environ['E2E_RUN']);bits=N.name.split('-');batch=int(bits[0][1:]);group=int(bits[1][1:])
 assert task==json.loads((Path(os.environ['E2E_RESOURCE'])/'sampling-plan.json').read_text())[batch-1][group]
 data=json.loads((A/'task-data-hashes.json').read_text())
 for path in task['ground_truth'].values():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==data[path],path
 assert json.loads((N/'export-parity.json').read_text())['phase']=='PASS_LOCAL_QWEN35_BASE_PROVENANCE'
 (A/'first-science-boundary.json').write_text(json.dumps(dict(phase='PASS',epoch=time.time(),source_data_runtime_checked=True,no_prior_scientific_attempts_imported=True)))
 _DONE=True
