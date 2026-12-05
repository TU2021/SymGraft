import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
from pathlib import Path
import json,shutil,hashlib,time
R=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)));L=R/'runs/lasr-qwen9b-synth-g0002-20261017';O=R/'runs/transform-lasr-paper-g0001-20261011';B=R/'runs/llmsr-qwen9b-synth-g0007-20261016';F=R/'runs/qwen9b-synth-baselines-g0002-20261017'
assert not(L/'manifest.json').exists(),'No duplicate LaSR preparation'
SS=L/'source-snapshot';SS.mkdir();shutil.copytree(B/'source-snapshot/llm-srbench',SS/'llm-srbench',ignore=shutil.ignore_patterns('__pycache__','*.pyc'));shutil.copytree(R/'baselines/transform-native-20261011/LaSR',SS/'LaSR',symlinks=True,ignore=shutil.ignore_patterns('.git','__pycache__','*.pyc'))
ids=sorted(f.stem for f in(L/'public-tasks/synth').glob('*.json'))
for k in ids:
 base=json.loads((L/'public-tasks/synth'/(k+'.json')).read_text());t=json.loads((B/'public-tasks'/(k+'.json')).read_text())
 for key in ['input_names','fit_path','seed','task_id','source']:assert base[key]==t[key],(k,key)
 assert len(t['symbol_descs'])==len(t['input_names'])+1
 (L/'public-tasks'/(k+'.json')).write_text(json.dumps(t,indent=2));shutil.copy2(L/'private-evaluation-tasks/synth'/(k+'.json'),L/'private-evaluation-tasks'/(k+'.json'))
m=json.loads((O/'manifest.json').read_text());m.update(run_id=L.name,host='g0002',task_ids=ids,model=str(R/'models/Qwen3.5-9B'),model_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',relay_port=35062,engine_ports=list(range(31201,31209)),benchmark_source=str(SS/'llm-srbench'),lasr_source=str(SS/'LaSR'),shared_fleet=str(F),authorization='Human g0002 baseline use plus prior fiveSynth129 batch',datasets=dict(synth=129,transform=0),startup='ExactSynth129 fresh; approved queued after RESTART result/cost/resource gate; no score gate');m['lasr']['concurrency']=64;m['execution_order']=['RESTART Synth129 and independent cost audit','LaSR Synth129'];m['llmsr_completion_required']=False;m['scientific_differences_from_paper']=['Frozen Qwen3.5-9B Synth129 local native reproduction/adaptation, seed42 single repeat instead of paper3repeats','Native 25x550GP full budget separate from task-global1000LLM responses allroles/invalid/uncertain','No new numericalfitter/operator/earlystop/budget/search changes'];(L/'manifest.json').write_text(json.dumps(m,indent=2))
for name in ['native_task.py','analyze_run.py','campaign64.py','relay.py']:shutil.copy2(O/'source'/name,L/'source'/('predecessor-'+name))
s=(O/'source/native_task.py').read_text().replace("choices=['llmsr','lasr']","choices=['lasr']").replace("LasrSearcher('LaSR-Coder'","LasrSearcher('LaSR-Qwen9B'");(L/'source/native_task.py').write_text(s)
# Reuse original Julia project/packages read-only, pin its manifest and all source bytes used.
hashes={str(f.relative_to(L)):hashlib.sha256(f.read_bytes()).hexdigest()for f in SS.rglob('*')if f.is_file()};(L/'scientific-source-hashes.json').write_text(json.dumps(hashes,indent=2));deps={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in Path(m['lasr_julia_project']).glob('*.toml')};(L/'Julia-dependency-hashes.json').write_text(json.dumps(deps,indent=2))
inputs={str(f.relative_to(L)):hashlib.sha256(f.read_bytes()).hexdigest()for sub in ['public-tasks','private-evaluation-tasks']for f in(L/sub).glob('*.json')};(L/'task-input-flat-hashes.json').write_text(json.dumps(inputs,indent=2))
(L/'queue-authorization.json').write_text(json.dumps(dict(phase='APPROVED_PREPARED_WAITING_RESTART_COST_GATE',epoch=time.time(),predecessor=str(R/'runs/restart-qwen9b-synth-g0002-20261017'),no_new_sampling=True,no_new_numerical_fit=True,conditions=['RESTART exact129outcomes and independent raw failed/uncertain/cost audit','Shared fleet healthy and no active RESTART E2E/native consumers','LaSR source/task/model/nativebudget/env launch preflight PASS'],authorized_concurrency64=True,stop_engines=False),indent=2));print(json.dumps(dict(LaSR_prepared=True,science_files=len(hashes),tasks129=True,not_started=True)))
