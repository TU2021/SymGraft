"""Install a private data/resource adaptation of the already validated Ours driver."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[2]))
import ast, hashlib, json, os, py_compile, shutil, time
from pathlib import Path
import numpy as np

ROOT=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
N=ROOT/'runs/LLMSR-fourcase-Qwen35-five-seeds-g0007-20261104'
OLD=ROOT/'runs/R1-step40-GRshape-Transform111-g2g3-20261103/g0003'
S=OLD/'resource/owned-g7-proposal32k-0001-immediate-20261104'
R=N/'ours-rl40';A=R/'resource/fresh-official-fourcase'
assert not (A/'driver-launch.json').exists(), 'Do not redeploy after scientific launch'
A.mkdir(parents=True,exist_ok=True)
for name in ['source','snapshot']:
    shutil.copytree(S/name,A/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ['driver.py','repair_json.py','repair_support.py']:
    shutil.copy2(S/name,A/name)
for name in ['needs-action','comparisons']:(A/name).mkdir(exist_ok=True)
(R/'resource/task-round-authorizations').mkdir(parents=True,exist_ok=True)
tasks=json.load(open(N/'tasks.json'))
assert len(tasks)==20
for t in tasks:
    for p in [t['ground_truth']['fit_path'],t['ground_truth']['reward_path'],t['ood_path']]:
        a=np.load(p)['points'];assert a.shape[1]==len(t['input_names'])+1 and np.isfinite(a).all()
    assert len(t['messages'])==2
    assert not any(k in str(t['messages']) for k in ['ground_truth','reward_path','ood_path'])
(A/'tasks.json').write_text(json.dumps(tasks,indent=2))
(R/'tasks-transform.json').write_text(json.dumps(tasks,indent=2))
shutil.copy2(OLD/'tools.json',R/'tools.json')
shutil.copy2(OLD/'resource/frozen-runtime-environment.json',R/'resource/frozen-runtime-environment.json')
states=[]
for host in ['g0002','g0003']:
    oldrun=OLD.parent/host
    for t in json.load(open(oldrun/'tasks-transform.json')):
        states.append(str(oldrun/'transform/GR-shape-Qwen35-RL40'/t['task_id']/'state.json'))
assert len(states)==111
(A/'synth-state-paths.json').write_text(json.dumps(states,indent=2))
def pins(paths):return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(R/'resource/task-data-hashes.json').write_text(json.dumps(pins(list((N/'data').rglob('*.npz'))+[N/'tasks.json']),indent=2))
for name in ['execution-source-hashes.json','runtime-pins.json']:
    old=json.load(open(OLD/'resource'/name))
    # Keep runtime physical pins; copied code has its own exhaustive source map.
    physical={p:h for p,h in old.items() if not p.startswith(str(OLD))}
    for p,h in physical.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    (R/'resource'/name).write_text(json.dumps(physical,indent=2))
for p in A.rglob('*.py'):py_compile.compile(str(p),doraise=True)
(A/'source-pins.json').write_text(json.dumps(pins(list(A.rglob('*.py'))),indent=2))
(A/'offline-tests.json').write_text(json.dumps(dict(phase='PASS',cases=4,seeds=5,tasks=20,
    untouched_scientific_driver=hashlib.sha256((S/'driver.py').read_bytes()).hexdigest()==hashlib.sha256((A/'driver.py').read_bytes()).hexdigest(),
    fixed_data=True,no_reference_in_messages=True,existing_transform_reservations=111,
    scientific_model_calls=0,numerical_fits=0,epoch=time.time()),indent=2))
env=json.load(open(S/'environment.json'))
keep=['PATH','PYTHON_JULIAPKG_PROJECT','PYTHON_JULIAPKG_EXE','PYTHON_JULIAPKG_OFFLINE','JULIA_DEPOT_PATH','JULIA_PKG_OFFLINE','JULIA_PKG_SERVER','JULIA_NUM_THREADS','PYTHON_JULIACALL_THREADS','JULIA_PYTHONCALL_EXE']
env={k:env[k] for k in keep if k in env}
env.update(GR_RUN=str(R),REPAIR_RESOURCE=str(A),GR_EVAL_SERVED_MODEL=str(ROOT/'runs/R1-step40-GRshape-Synth129-g2g3-20261102/g0003/model-step40'),
    ABLATION_ARM='FULL',GR_GROUP='Ours-RL40',GR_VARIANT='shape',GR_STAGE='full',GR_REUSE_FLEET='1',GR_CONCURRENCY='20',
    FROZEN_JULIA_ENV_FILE=str(R/'resource/frozen-runtime-environment.json'),
    PYTHONPATH=os.pathsep.join([str(A),str(A/'source'),str(A/'snapshot')]),
    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
(A/'launch-environment.json').write_text(json.dumps(env,indent=2))
(N/'current-authority.json').write_text(json.dumps(dict(phase='PREPARED_OFFLINE_PASS',
    total_runs=180,active_phase='Ours+RL twenty independent case-seed runs',resource=str(A),
    baseline160='Prepared task matrix; native adapters must pass their own preflight before launch',
    gpu_scope=list(range(7)),excluded_gpu=7,combined_cap=64,epoch=time.time()),indent=2))
print(json.dumps(dict(phase='OFFLINE_PASS',resource=str(A),tasks=20)))
