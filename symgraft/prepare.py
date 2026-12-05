"""Prepare two isolated authorized G-R batches without modifying previous runs."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[1]))
import argparse,hashlib,json,shutil
from pathlib import Path
ROOT=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
BASE=ROOT/'runs/llmsrbench-mixed-search-A-g0001-20261005'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--host',choices=['g0001','g0002'],required=True)
    args=parser.parse_args();group='GR-effective' if args.host=='g0001' else 'GR-full'
    run=ROOT/'runs'/f'{group}-synth-{args.host}-20261007';run.mkdir(parents=True,exist_ok=True)
    if (run/'prepared.json').exists():print(run);return
    shutil.copytree(BASE/'source',run/'source',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(BASE/'source-snapshot',run/'source-snapshot',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(BASE/'source/run_search_guidance.py',run/'source/original_A.py')
    for p in Path(__file__).parent.glob('*.py'):
        if p.resolve()!=(run/'source'/p.name).resolve():shutil.copy2(p,run/'source'/p.name)
    shutil.copy2(BASE/'tools.json',run/'tools.json');shutil.copy2(BASE/'tasks/synth.json',run/'tasks-synth.json')
    dev=json.loads((ROOT/'runs/efg-search-20261006/pilot-A/tasks/dev.json').read_text())
    (run/'development-task.json').write_text(json.dumps(dev[0],indent=2))
    tasks=json.loads((run/'tasks-synth.json').read_text());assert len(tasks)==129
    manifest=dict(host=args.host,group=group,model='Qwen3-Coder-30B-A3B-Instruct',tasks=129,
        outer_rounds=40,max_assistant_responses=25,combined_trajectory_allowance=16384,model_context=32768,
        tp=1,engines=8,concurrency=16,cpu_search_workers=2,fit_concurrency=4,rl=False,bank=False,
        first_round='Byte-identical A first episodes',fitter='mixed-fit-20261005',selector='Original visible MSE',
        interventions=['amplitude normalization','pre-beam parameter feasibility','conditional residual feature selection','structure family management'],
        fresh_exploration=group=='GR-full',stagnation_rounds=3,minimum_relative_mse_improvement=.01,
        regular_episode='one proposal plus max24 solver responses',fresh_episode='no proposal/composition/inherited equations; max25 solver responses',
        pilot_tasks=[0,1,3,4],pilot_outer_rounds=2,full_release='Automatic after implementation gates; never benchmark score',
        authorization='User approved stopping old campaigns; g0001 effective combination, g0002 full G-R on 2026-10-07')
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2))
    hashes={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ['source','source-snapshot'] for p in (run/folder).rglob('*.py')}
    (run/'source-hashes.json').write_text(json.dumps(hashes,indent=2));(run/'prepared.json').write_text(json.dumps(dict(tasks=129,group=group)))
    print(run)
if __name__=='__main__':main()
