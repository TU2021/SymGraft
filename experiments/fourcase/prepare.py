"""Prepare fixed official splits and a paired five-seed, nine-condition campaign."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[2]))
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
REMOTE = ('@SYMGRAFT_RUNTIME_ROOT@/runs/LLMSR-fourcase-Qwen35-five-seeds-g0007-20261104'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT))
SOURCE = OUT.parent/'llmsr-fourcase-overlap-audit-20261104/original-official-data'
spec=importlib.util.spec_from_file_location('official_prompt',OUT/'official_prompt.py')
prompt=importlib.util.module_from_spec(spec);spec.loader.exec_module(prompt)
cases={
 'oscillator1':('a',['x','v'],['Acceleration of a nonlinear oscillator','Position','Velocity']),
 'oscillator2':('a',['t','x','v'],['Acceleration of a driven nonlinear oscillator','Time','Position','Velocity']),
 'bactgrow':('db',['b','s','temp','pH'],['E. coli population growth rate','Bacterial population','Substrate concentration','Temperature','pH']),
 'stressstrain':('stress',['strain','temp'],['Stress of aluminium 6061-T651 in tensile tests','Strain','Temperature']),
}
methods=['LaSR','LLM-SR','EvoSR','CoEvo','SR-Scientist','RESTART','IGSR','Ours','Ours+RL']
tasks=[];matrix=[];hashes={}
for name,(target,names,desc) in cases.items():
    folder=OUT/'data'/name;folder.mkdir(parents=True,exist_ok=True)
    for src,dst in [('train','train'),('test_id','test'),('test_ood','ood')]:
        csv=SOURCE/name/(src+'.csv');f=pd.read_csv(csv)
        assert list(f.columns)==names+[target]
        points=f[[target]+names].to_numpy(dtype=np.float64)
        assert np.isfinite(points).all()
        np.savez_compressed(folder/(dst+'.npz'),points=points)
        hashes[str(csv)]=hashlib.sha256(csv.read_bytes()).hexdigest()
    header='def equation('+', '.join(n+': np.ndarray' for n in names)+', params: np.ndarray) -> np.ndarray:'
    part2=header+'\n    """ Mathematical function for '+desc[0]+'\n\n    Args:\n'
    part2+='\n'.join('        '+n+': A numpy array representing observations of '+d+'.' for n,d in zip(names,desc[1:]))
    part2+='\n        params: Array of numeric constants or parameters to be optimized\n\n    Return:\n        A numpy array representing '+desc[0]+' as the result of applying the mathematical function to the inputs.\n    """\n'
    part2+='    output = '+' + '.join('params['+str(i)+'] * '+n for i,n in enumerate(names))+' + params['+str(len(names))+']\n    return output\n\n'
    ast.parse(part2)
    part1='Find the mathematical function skeleton that represents '+desc[0]+', given data on '+', '.join(desc[1:])+'.\n'
    messages=[dict(role='system',content=prompt.SYSTEM_PROMPT.format(part2=part2,mape_threshold_percentage='0.1000%',mape_threshold=.001)),
              dict(role='user',content=prompt.USER_PROMPT_WITH_MEMORY.format(part1=part1,part2=part2,previous_turn_context='',mape_threshold_percentage='0.1000%'))]
    for seed in range(5):
        tid=name+'__seed'+str(seed)
        t=dict(index=len(tasks),task_id=tid,case_id=name,source='llmsr_original_four',original_id=name,
               seed=seed,search_seed=seed,input_names=names,symbol_descs=desc,messages=messages,
               ground_truth=dict(fit_path=REMOTE+'/data/'+name+'/train.npz',reward_path=REMOTE+'/data/'+name+'/test.npz'),
               ood_path=REMOTE+'/data/'+name+'/ood.npz')
        tasks.append(t)
        for method in methods:
            matrix.append(dict(run_id=method+'/'+tid,method=method,case_id=name,seed=seed,task_id=tid,
                               model='Qwen3.5-9B ckpt40' if method=='Ours+RL' else 'Qwen3.5-9B original',
                               status='PREPARED_PENDING_NATIVE_PREFLIGHT'))
assert len(tasks)==20 and len(matrix)==180 and len({x['run_id'] for x in matrix})==180
(OUT/'tasks.json').write_text(json.dumps(tasks,indent=2,ensure_ascii=False))
(OUT/'matrix180.json').write_text(json.dumps(matrix,indent=2))
(OUT/'source-data-hashes.json').write_text(json.dumps(hashes,indent=2))
(OUT/'authorization.json').write_text(json.dumps(dict(
    user_authorized=True,host='g0007',gpus=list(range(7)),excluded_gpu=7,
    cases=list(cases),methods=methods,seeds=list(range(5)),total_runs=180,
    model_scope='User chose Qwen3.5-9B original seven baselines + Ours + ckpt40 Ours+RL',
    fixed_official_splits=True,resample_data=False,automatic_fresh_retry=False,
    seed_scope='Search/LLM/numerical stochasticity; dataset and ID/OOD splits stay fixed',
    native_budgets='Preserve previously audited full native budget per method; do not label budgets equal',
    selection='Per-method native visible-data selection; never ID/OOD or best-of-five selection',
    reporting='Per-case five raw values, mean and sample SD, median; ID/OOD NMSE and R2 separately; failures and all costs retained',
    campaign_task_cap=64,initial_ours_rl_concurrency=20,
    model_transition='Do not retire or repurpose a service while any old/new consumer depends on it',
    scope_note='No Coder30B experiment, training change, or manuscript numbers authorized by this file'
),indent=2))
print(json.dumps(dict(tasks=len(tasks),runs=len(matrix),data_splits=12,phase='PREPARED_CPU_VALIDATED')))
