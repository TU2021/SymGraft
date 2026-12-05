import os,json,hashlib,time
from pathlib import Path
A=Path(os.environ['REPAIR_RESOURCE']);N=Path(os.environ['GR_RUN']);C=Path(os.environ['ABLATION_CAMPAIGN']);_DONE=False
def task_home(run,group,tid):return run/'synth'/group/tid
def faults(arm):return sorted((A/'needs-action').glob('*.json'))
def fault_path(arm,tid):return A/'needs-action'/(tid+'.json')
def guard():
 global _DONE
 if _DONE:return
 for file,h in json.loads((C/'resource/source-pins.json').read_text()).items():
  with Path(file).open('rb')as f:assert _digest(f)==h,file
 for name in ['task-data-hashes.json','runtime-pins.json']:
  for file,h in json.loads((C/'resource'/name).read_text()).items():
   with Path(file).open('rb')as f:assert _digest(f)==h,file
 assert json.loads((C/'resource/offline-tests.json').read_text())['phase']=='PASS'
 _DONE=True
def authorize_task_once(t,outer):
 p=N/'resource/task-round-authorizations'/('%s-round-%02d.json'%(t['task_id'],outer))
 assert not p.exists(),'No existing round may be scientifically replayed in a fresh attempt'
 with p.open('x')as f:json.dump(dict(task=t['task_id'],outer=outer,epoch=time.time(),fresh_authorized_ablation=True),f)

def _digest(f):
 h=hashlib.sha256()
 for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
