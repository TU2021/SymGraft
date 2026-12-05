"""Frozen-base two-condition outer search; all adaptive decisions use fit data only."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[1]))
import argparse
import asyncio
import copy
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
PREVIOUS = ROOT / 'runs/llmsrbench-base-step80-v7-20260930'
RUN = Path(os.environ['SR_SEARCH_RUN'])
GROUP = os.environ['SR_SEARCH_GROUP']
assert GROUP in ['A','B','C']
GROUPS = [(GROUP, False)]
os.environ['S1_SR_SANDBOX_IMAGE']='symgraft/bfgs-tools:checked-20261203'
sys.path.insert(0,str(Path(os.environ['REPAIR_RESOURCE'])/'snapshot'))
STAGES = [5, 10, 20, 40]
CONFIG = dict(max_assistant_turns=25, max_completion_tokens=16384,
              trajectory_token_budget=16384, max_model_len=32768,
              temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0,
              repetition_penalty=1.0, presence_penalty=0.0,
              final_submission=True, training_updates=0)


def read(path):
    return __import__('repair_json').loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(__import__('repair_json').dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def status(phase, **kwargs):
    save(RUN / 'status.json', dict(phase=phase, pid=os.getpid(),
         updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kwargs))


def merge_pool(pool, additions):
    best = {c['code']: c for c in pool}
    for c in additions:
        if not c.get('valid') or not isinstance(c.get('mse'), (int, float)) or not math.isfinite(c['mse']):
            continue
        if c['code'] not in best or c['mse'] < best[c['code']]['mse']:
            best[c['code']] = c
    return list(best.values())


def memory_context(pool, notes=None):
    from search_guidance import select, candidate_id
    chosen=select(pool,diverse=GROUP=='C')
    if not chosen:return '',[]
    text=('\n\nIn the previous turn, some equations have been explored.\n'
          'Their performance (MAPE score) is listed below, sorted from lowest to highest error.\n'
          'You can use these experiences as inspiration to help you design a better equation.\n'
          '\n--- Previously Explored Equations ---')
    for c in chosen:
        text+=f"\n\n# MAPE: {c['mape']:.4%}\n{c['code'].strip()}"
        text+='\nCandidate ID: '+candidate_id(c)
        text+='\nFitted parameters: '+json.dumps(c.get('params'))
    return text+'\n\n-------------------------------------\n',chosen


def next_target(target, additions):
    values = [c['mape'] for c in additions if c.get('valid')
              and isinstance(c.get('mape'), (int, float))
              and math.isfinite(c['mape']) and 0 <= c['mape'] < target]
    if not values:
        return target, False
    best = min(values)
    if best < 1e-6:
        return target, True
    value = 10 ** math.floor(math.log10(best))
    if value >= best:
        value /= 10
    return value, False


def prompt(task, target, pool, notes=None):
    task = copy.deepcopy(task)
    for msg in task['messages']:
        msg['content'] = msg['content'].replace('0.1000%', f'{target:.4%}').replace(
            'if mape < 0.001:', f'if mape < {target!r}:')
    context, chosen = memory_context(pool, notes)
    task['messages'][1]['content'] += context
    return task, chosen


def refit_terminal(pool, task, folder):
    from s1sr.metrics import select_candidate,reward_from_mape
    import numpy as np
    from run_llmsrbench_four_groups import heldout_metrics
    candidate=select_candidate(pool)
    if candidate is None:return dict(score=0.,valid=False,reason='no_valid_evaluated_candidate')
    result,diagnostic=mixed_execute(dict(mode='fit',code=candidate['code'],
        fit_points=np.load(task['ground_truth']['fit_path'])['points'].tolist(),
        reward_points=np.load(task['ground_truth']['reward_path'])['points'].tolist()),folder,'terminal_refit')
    mape=result.get('reward_eval',{}).get('mape')
    terminal=dict(score=reward_from_mape(mape) if result.get('valid') else 0.,valid=bool(result.get('valid')),
        selected_code=candidate['code'],selected_params=result.get('params'),metrics=result.get('reward_eval',{}),
        error=result.get('error'),fit_diagnostics=diagnostic)
    terminal['benchmark_metrics']=heldout_metrics({'terminal':terminal},task)
    return terminal


def mixed_execute(payload,folder,label):
    from s1sr.executor import execute
    if payload.get('mode')=='fit':payload=dict(payload,fit_method='original')
    result=execute(payload,timeout=90)
    diagnostic=result.pop('fit_diagnostics',None)
    if payload.get('mode')=='fit':
        entry=dict(label=label,fit_method='original',code=payload['code'],valid=result.get('valid'),fit=result.get('fit'),diagnostics=diagnostic)
        with (folder/'fit-audit.jsonl').open('a') as f:f.write(__import__('repair_json').dumps(entry,allow_nan=False)+'\n')
    return result,diagnostic


async def mixed_tool(name,args,fit_path,folder):
    import numpy as np
    from s1sr.formula import clean_code
    if name not in ['equation_evaluator','data_analyzer']:raise ValueError('Unexpected tool')
    mode='fit' if name=='equation_evaluator' else 'analyze'
    code=args.get('equation' if mode=='fit' else 'code','')
    if not isinstance(code,str):return dict(valid=False,error='Code must be a string'),None
    result,_=await asyncio.to_thread(mixed_execute,dict(mode=mode,code=code,
                    fit_points=np.load(fit_path)['points'].tolist()),folder,'tool')
    candidate=None
    if mode=='fit':candidate=dict(code=clean_code(code) if result.get('valid') else code,
        valid=bool(result.get('valid')),mse=result.get('fit',{}).get('mse'),params=result.get('params'))
    return result,candidate


def summarize(dataset, tasks, limit):
    output = {}
    for group, _ in GROUPS:
        rows = []
        for task in tasks:
            state_path = RUN / dataset / group / task['task_id'] / 'state.json'
            if not state_path.exists():
                continue
            state = read(state_path)
            if state['round'] < limit and not state['stopped']:
                continue
            n = min(state['round'], limit)
            result = read(state_path.parent / f'round-{n:02d}' / 'summary.json')
            rows.append(dict(task_id=task['task_id'], source=task['source'],
                             actual_rounds=n, **{k: result[k] for k in ['terminal', 'totals', 'stopped']}))
        counts = {}
        for split in ['id', 'ood']:
            if split == 'ood' and dataset == 'transform':
                continue
            for metric, threshold in [('nmse', .001), ('nmse', 1e-6), ('mape', .001)]:
                counts[f'{split}_{metric}_below_{threshold}'] = sum(
                    isinstance(x['terminal'].get('benchmark_metrics', {}).get(split, {}).get(metric), (int, float))
                    and x['terminal']['benchmark_metrics'][split][metric] < threshold for x in rows)
        output[group] = dict(completed=len(rows), expected=len(tasks),
            mean_reward=sum(x['terminal']['score'] for x in rows)/len(rows) if rows else None,
            valid_equations=sum(x['terminal']['valid'] for x in rows),
            totals={key: sum(x['totals'][key] for x in rows) for key in
                    ['completion_tokens', 'prompt_tokens', 'tool_calls', 'search_calls', 'search_episodes', 'wall_seconds', 'notebook_prompt_tokens', 'notebook_completion_tokens', 'notebook_seconds']},
            threshold_counts=counts, acc_counts={t:sum(x['terminal'].get('metrics',{}).get('acc_'+t,0) for x in rows) for t in ['0.1','0.01','0.001']}, rows=rows)
    save(RUN / 'comparisons' / f'{dataset}-round-{limit:02d}.json', output)
    return output


async def evaluate(dataset, tasks, schemas, index, client, tokenizer, limit):
    from s1sr.aligned_inference import run_episode
    from s1sr.tool_runtime import execute_project_tool
    import run_retrieval_four_groups as retrieval
    model = ROOT / 'models/Qwen3-Coder-30B-A3B-Instruct'
    from search_guidance import reflect, format_memory
    sem = asyncio.Semaphore(16)

    async def one(original, group, bank):
        home = RUN / dataset / group / original['task_id']
        state = dict(round=0, target=.001, stopped=False, pool=[], notebook=None, totals=dict(
            completion_tokens=0, prompt_tokens=0, tool_calls=0, search_calls=0,
            search_episodes=0, wall_seconds=0.0, notebook_prompt_tokens=0, notebook_completion_tokens=0, notebook_seconds=0.0))
        for outer in range(1, limit+1):
            if state['stopped']:
                break
            folder = home / f'round-{outer:02d}'
            summary_path = folder / 'summary.json'
            if summary_path.exists():
                result = read(summary_path)
                state = dict(round=outer, target=result['next_target'], stopped=result['stopped'],
                             pool=merge_pool(state['pool'], result['new_candidates']), notebook=result['notebook'], totals=result['totals'])
                save(home / 'state.json', state)
                continue
            async with sem, client.lease() as active_client:
                task, chosen = prompt(original, state['target'], state['pool'])
                task['messages'][1]['content'] += format_memory(state['notebook'])
                tools = copy.deepcopy(schemas)
                if bank:
                    task['messages'][0]['content'] += retrieval.INSTRUCTION
                    tools.append(retrieval.SCHEMA)
                folder.mkdir(parents=True, exist_ok=True)
                calls = 0
                additions = []

                async def execute(name, args, fit):
                    nonlocal calls
                    if name == 'search_experience':
                        calls += 1
                        if calls > 2:
                            return dict(valid=False, error='Search budget exhausted.'), None
                        try:
                            return await asyncio.to_thread(index.search, args.get('query'), 'initial-v7'), None
                        except ValueError as exc:
                            return dict(valid=False, error=str(exc)), None
                    result, candidate = await mixed_tool(name, args, fit, folder)
                    if candidate is not None:
                        candidate = dict(candidate, mape=result.get('fit', {}).get('mape'), outer_round=outer)
                        additions.append(candidate)
                    return result, candidate

                # Do not score hidden data inside a trajectory. Hidden scoring follows fit-only selection.
                def no_score(candidates, ground_truth):
                    return dict(valid=False, score=0.0, reason='Deferred to cumulative fit-only selection')

                start = time.monotonic()
                seed = (original['seed'] + (outer-1)*1000003) % (2**31)
                solver_path = folder/'solver-complete.json'
                if solver_path.exists():
                    record = read(solver_path)
                    additions = record['candidates']
                    calls = sum(h['tool']=='search_experience' for h in record['tool_history'])
                else:
                    for attempt in range(3):
                        calls = 0
                        additions = []
                        seed = (original['seed'] + (outer-1)*1000003) % (2**31)
                        record = await run_episode(task, active_client, str(model), tools,
                            dict(CONFIG, seed=seed, _tokenizer=tokenizer), folder,
                            tool_executor=execute, scorer=no_score)
                        if record['finish_reason'] not in ['api_error', 'tool_error']:
                            break
                        save(folder / f'failed-attempt-{attempt}.json', record)
                    if record['finish_reason'] in ['api_error', 'tool_error']:
                        raise RuntimeError(f'Persistent episode failure: {dataset} {group} {original["task_id"]} {outer}')
                    save(solver_path,record)
                pool = merge_pool(state['pool'], additions)
                _, selected = memory_context(pool)
                if GROUP=='A':
                    notebook=None;note_usage=dict(prompt_tokens=0,completion_tokens=0,wall_seconds=0.)
                else:
                    notebook, note_usage = await reflect(original, selected, record, state['notebook'], active_client, str(model), tokenizer, folder, save, seed)
                terminal = await asyncio.to_thread(refit_terminal, pool, original, folder)
                target, stopped = next_target(state['target'], additions)
                totals = dict(state['totals'])
                totals['notebook_prompt_tokens'] += note_usage['prompt_tokens']
                totals['notebook_completion_tokens'] += note_usage['completion_tokens']
                totals['notebook_seconds'] += note_usage['wall_seconds']
                totals['completion_tokens'] += record.get('total_completion_tokens', 0)
                totals['prompt_tokens'] += sum(t['response'].get('usage', {}).get('prompt_tokens', 0) for t in record['turns'])
                totals['tool_calls'] += len(record['tool_history'])
                totals['search_calls'] += calls
                totals['search_episodes'] += int(calls > 0)
                totals['wall_seconds'] += time.monotonic()-start
                result = dict(dataset=dataset, group=group, task_id=original['task_id'], outer_round=outer,
                    target=state['target'], next_target=target, stopped=stopped, terminal=terminal, notebook=notebook, notebook_usage=note_usage,
                    new_candidates=additions, memory_candidates=chosen, totals=totals,
                    finish_reason=record['finish_reason'], inner_turns=len(record['turns']),
                    actual_search_calls=calls, candidate_pool_size=len(pool))
                # Commit summary before state; replay of summaries repairs an interrupted state write.
                save(summary_path, result)
                state = dict(round=outer, target=target, stopped=stopped, pool=pool, notebook=notebook, totals=totals)
                save(home / 'state.json', state)
                status('EVALUATING', dataset=dataset, stage=limit, group=group,
                       task_id=original['task_id'], outer_round=outer, reward=terminal['score'])
                print(json.dumps({k: result[k] for k in ['dataset', 'group', 'task_id', 'outer_round', 'stopped', 'actual_search_calls']}), flush=True)
    await asyncio.gather(*(one(t, g, b) for t in tasks for g, b in GROUPS))


def main():
    sys.path.insert(0, str(RUN/'source-snapshot'))
    from notebook_fleet import start_fleet, stop_fleet, ClientPool
    import run_llmsrbench_four_groups
    from sr_memory_service import BankIndex
    from transformers import AutoTokenizer
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = {d:read(RUN/'tasks'/f'{d}.json') for d in ['synth']}
        schemas = read(RUN/'tools.json')
        index = None
        model = ROOT/'models/Qwen3-Coder-30B-A3B-Instruct'
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        status('STARTING_FLEET')
        servers = start_fleet(RUN, ROOT, save)
        status('EVALUATING', stage=3)
        async def run():
            pool=ClientPool()
            try:
                pilot = [tasks['synth'][i] for i in [0,1,3,4]]
                status('PILOT', tasks=4, conditions=len(GROUPS), outer_rounds=2)
                await evaluate('synth', pilot, schemas, index, pool, tokenizer, 2)
                from search_guidance import format_memory
                pilot_checks = []
                for task in pilot:
                    for group,_ in GROUPS:
                        home = RUN/'synth'/group/task['task_id']
                        state = read(home/'state.json')
                        if state['round'] >= 2 and GROUP!='A':
                            prev = read(home/'round-01'/'notebook.json')['notebook']
                            rec = read(home/'round-02'/f'task-{task["index"]:02d}.json')
                            content = rec['turns'][0]['request']['messages'][1]['content']
                            assert format_memory(prev) in content
                            assert content.count('--- Search Guidance from Previous Episodes ---') == 1
                        pilot_checks.append(dict(task_id=task['task_id'],group=group,rounds=state['round'],stopped=state['stopped']))
                save(RUN/'pilot-complete.json',dict(checks=pilot_checks))
                summarize('synth',pilot,1)
                summarize('synth',pilot,2)
                status('PILOT_READY',group=GROUP,tasks=4)
                while not (RUN/'pilot-reviewed.json').exists():
                    await asyncio.sleep(10)
                for limit in STAGES:
                    status('EVALUATING', stage=limit)
                    await asyncio.gather(*(evaluate(dataset,tasks[dataset],schemas,index,pool,tokenizer,limit) for dataset in tasks))
                    for dataset in tasks:
                        for k in sorted(set([1, limit])):summarize(dataset,tasks[dataset],k)
                checks=[]
                for dataset in tasks:
                    for task in tasks[dataset]:
                        for group,_ in GROUPS:
                            home=RUN/dataset/group/task['task_id']
                            state=read(home/'state.json')
                            for n in range(2,state['round']+1) if GROUP!='A' else []:
                                prev=read(home/f'round-{n-1:02d}'/'notebook.json')['notebook']
                                rec=read(home/f'round-{n:02d}'/f'task-{task["index"]:02d}.json')
                                content=rec['turns'][0]['request']['messages'][1]['content']
                                from search_guidance import format_memory
                                assert format_memory(prev) in content
                                assert content.count('--- Search Guidance from Previous Episodes ---') == 1
                                assert '\nComment: ' not in content
                            checks.append(dict(dataset=dataset,group=group,task_id=task['task_id'],rounds=state['round'],notebook=state['notebook']))
                save(RUN/'full-complete.json',dict(checks=checks))
            finally:await pool.close()
        try:asyncio.run(run())
        finally:stop_fleet(servers)
        status('COMPLETE',tasks=129,conditions=len(GROUPS),max_outer_rounds=40)


def format_notebook_for_check(note):
    from task_notebook import format_note
    return format_note(note)


if __name__ == '__main__':
    try:main()
    except Exception as exc:
        status('FAILED', error=repr(exc))
        raise
