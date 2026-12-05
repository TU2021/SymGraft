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
RUN = ROOT / 'runs/llmsrbench-base-v7-outer40-turn25-restored-20261001'
GROUPS = [('base_no_bank', False), ('base_v7', True)]
STAGES = [5, 10, 20, 40]
CONFIG = dict(max_assistant_turns=25, max_completion_tokens=16384,
              trajectory_token_budget=16384, max_model_len=32768,
              temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0,
              repetition_penalty=1.0, presence_penalty=0.0,
              final_submission=True, training_updates=0)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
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


def memory_context(pool):
    valid = sorted((c for c in pool if isinstance(c.get('mape'), (int, float))
                    and math.isfinite(c['mape'])), key=lambda c: c['mape'])
    chosen = []
    last = float('-inf')
    for c in valid:
        if c['mape'] - last >= 0.005:
            chosen.append(c)
            last = c['mape']
        if len(chosen) == 3:
            break
    if not chosen:
        return '', []
    text = ('\n\nIn the previous turn, some equations have been explored.\n'
            'Their performance (MAPE score) is listed below, sorted from lowest to highest error.\n'
            'You can use these experiences as inspiration to help you design a better equation.\n'
            '\n--- Previously Explored Equations ---')
    for c in chosen:
        text += f"\n\n# MAPE: {c['mape']:.4%}\n{c['code'].strip()}"
    return text + '\n\n-------------------------------------\n', chosen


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


def prompt(task, target, pool):
    task = copy.deepcopy(task)
    for msg in task['messages']:
        msg['content'] = msg['content'].replace('0.1000%', f'{target:.4%}').replace(
            'if mape < 0.001:', f'if mape < {target!r}:')
    context, chosen = memory_context(pool)
    task['messages'][1]['content'] += context
    return task, chosen


def refit_terminal(pool, task):
    """Use the original single-trajectory terminal scorer on cumulative candidates."""
    from s1sr.reward import score_episode
    from run_llmsrbench_four_groups import heldout_metrics
    terminal = score_episode(pool, task['ground_truth'])
    terminal['benchmark_metrics'] = heldout_metrics({'terminal': terminal}, task)
    return terminal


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
                    ['completion_tokens', 'prompt_tokens', 'tool_calls', 'search_calls', 'search_episodes', 'wall_seconds']},
            threshold_counts=counts, rows=rows)
    save(RUN / 'comparisons' / f'{dataset}-round-{limit:02d}.json', output)
    return output


async def evaluate(dataset, tasks, schemas, index, client, tokenizer, limit):
    from s1sr.aligned_inference import run_episode
    from s1sr.tool_runtime import execute_project_tool
    import run_retrieval_four_groups as retrieval
    model = ROOT / 'models/Qwen3-Coder-30B-A3B-Instruct'
    sem = asyncio.Semaphore(16)

    async def one(original, group, bank):
        home = RUN / dataset / group / original['task_id']
        state = dict(round=0, target=.001, stopped=False, pool=[], totals=dict(
            completion_tokens=0, prompt_tokens=0, tool_calls=0, search_calls=0,
            search_episodes=0, wall_seconds=0.0))
        for outer in range(1, limit+1):
            if state['stopped']:
                break
            folder = home / f'round-{outer:02d}'
            summary_path = folder / 'summary.json'
            if summary_path.exists():
                result = read(summary_path)
                state = dict(round=outer, target=result['next_target'], stopped=result['stopped'],
                             pool=merge_pool(state['pool'], result['new_candidates']), totals=result['totals'])
                save(home / 'state.json', state)
                continue
            async with sem:
                task, chosen = prompt(original, state['target'], state['pool'])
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
                    result, candidate = await execute_project_tool(name, args, fit)
                    if candidate is not None:
                        candidate = dict(candidate, mape=result.get('fit', {}).get('mape'), outer_round=outer)
                        additions.append(candidate)
                    return result, candidate

                # Do not score hidden data inside a trajectory. Hidden scoring follows fit-only selection.
                def no_score(candidates, ground_truth):
                    return dict(valid=False, score=0.0, reason='Deferred to cumulative fit-only selection')

                start = time.monotonic()
                for attempt in range(3):
                    calls = 0
                    additions = []
                    seed = (original['seed'] + (outer-1)*1000003) % (2**31)
                    record = await run_episode(task, client, str(model), tools,
                        dict(CONFIG, seed=seed, _tokenizer=tokenizer), folder,
                        tool_executor=execute, scorer=no_score)
                    if record['finish_reason'] not in ['api_error', 'tool_error']:
                        break
                    save(folder / f'failed-attempt-{attempt}.json', record)
                if record['finish_reason'] in ['api_error', 'tool_error']:
                    raise RuntimeError(f'Persistent episode failure: {dataset} {group} {original["task_id"]} {outer}')
                pool = merge_pool(state['pool'], additions)
                terminal = await asyncio.to_thread(refit_terminal, pool, original)
                target, stopped = next_target(state['target'], additions)
                totals = dict(state['totals'])
                totals['completion_tokens'] += record.get('total_completion_tokens', 0)
                totals['prompt_tokens'] += sum(t['response'].get('usage', {}).get('prompt_tokens', 0) for t in record['turns'])
                totals['tool_calls'] += len(record['tool_history'])
                totals['search_calls'] += calls
                totals['search_episodes'] += int(calls > 0)
                totals['wall_seconds'] += time.monotonic()-start
                result = dict(dataset=dataset, group=group, task_id=original['task_id'], outer_round=outer,
                    target=state['target'], next_target=target, stopped=stopped, terminal=terminal,
                    new_candidates=additions, memory_candidates=chosen, totals=totals,
                    finish_reason=record['finish_reason'], inner_turns=len(record['turns']),
                    actual_search_calls=calls, candidate_pool_size=len(pool))
                # Commit summary before state; replay of summaries repairs an interrupted state write.
                save(summary_path, result)
                state = dict(round=outer, target=target, stopped=stopped, pool=pool, totals=totals)
                save(home / 'state.json', state)
                status('EVALUATING', dataset=dataset, stage=limit, group=group,
                       task_id=original['task_id'], outer_round=outer, reward=terminal['score'])
                print(json.dumps({k: result[k] for k in ['dataset', 'group', 'task_id', 'outer_round', 'stopped', 'actual_search_calls']}), flush=True)
    await asyncio.gather(*(one(t, g, b) for t in tasks for g, b in GROUPS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        a = dict(code='a', valid=True, mse=2., mape=.01, params=[1.])
        b = dict(code='b', valid=True, mse=1., mape=.02, params=[1.])
        pool = merge_pool([a], [b, dict(a, mse=3.), dict(code='x', valid=False)])
        assert len(pool) == 2 and min(pool, key=lambda c:c['mse'])['code'] == 'b'
        assert memory_context(pool)[1][0]['code'] == 'a'
        assert next_target(.001, [dict(a, mape=.0003)]) == (.0001, False)
        assert next_target(.001, [dict(a, mape=0.)])[1]
        assert next_target(.001, [dict(a, mape=.1)]) == (.001, False)
        assert len(memory_context([dict(a, code=str(i), mape=.01+i*.001) for i in range(5)])[1]) == 1
        msg, _ = prompt(dict(messages=[dict(content='0.1000% if mape < 0.001:'), dict(content='task')]), .0001, pool)
        assert '0.0100%' in msg['messages'][0]['content'] and 'MAPE' in msg['messages'][1]['content']
        print('Outer-search fit-only selection, target, memory-gap and prompt tests passed.')
        return
    sys.path.insert(0, str(RUN/'source-snapshot'))
    import run_bank_routine_comparison as infra
    # Import legacy helpers before setting this run's server globals.
    import run_llmsrbench_four_groups
    from sr_memory_service import BankIndex
    from transformers import AutoTokenizer
    from openai import AsyncOpenAI
    infra.RUN = RUN
    infra.PORT = 30375
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'run.lock').open('a') as lock, (PREVIOUS/'evaluation.lock').open('a') as shared:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = {d:read(RUN/'tasks'/f'{d}.json') for d in ['synth','transform']}
        schemas = read(RUN/'tools.json')
        index = BankIndex(ROOT, RUN/'banks')
        assert len(index.search('Oscillatory residuals', 'initial-v7')['experiences']) == 3
        status('PREFLIGHT')
        # Verify original terminal refitting followed by benchmark metric evaluation.
        import numpy as np
        points = RUN/'metric-preflight.npz'
        np.savez(points, points=np.array([[2., 1.], [4., 2.]]))
        m = refit_terminal([dict(code='def equation(x, params):\n    return params[0]*x', params=[2.], valid=True, mse=0.)],
                          dict(ground_truth=dict(fit_path=str(points), reward_path=str(points)), ood_path=str(points)))
        assert m['score'] > .99 and m['benchmark_metrics']['ood']['mse'] < 1e-10, m
        save(RUN/'metric-preflight.json', m)
        model = ROOT/'models/Qwen3-Coder-30B-A3B-Instruct'
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        server = infra.start(model, 'outer-evaluation')
        async def run():
            client = AsyncOpenAI(base_url=f'http://127.0.0.1:{infra.PORT}/v1',api_key='EMPTY',max_retries=0)
            try:
                if not (RUN/'pilot-complete.json').exists():
                    for dataset in tasks:
                        await evaluate(dataset,tasks[dataset][:2],schemas,index,client,tokenizer,3)
                    # Confirm round-two prompts actually carry evaluated fit-only candidates.
                    checks=[]
                    for dataset in tasks:
                        for task in tasks[dataset][:2]:
                            for group,_ in GROUPS:
                                home=RUN/dataset/group/task['task_id']
                                state=read(home/'state.json')
                                if state['round']>=2:
                                    r2=read(home/'round-02/summary.json')
                                    r1=read(home/'round-01/summary.json')
                                    assert not any(c.get('valid') and c.get('mape') is not None for c in r1['new_candidates']) or r2['memory_candidates']
                                checks.append(dict(dataset=dataset,group=group,task_id=task['task_id'],rounds=state['round']))
                    save(RUN/'pilot-complete.json',dict(checks=checks))
                for limit in STAGES:
                    for dataset in tasks:
                        await evaluate(dataset,tasks[dataset],schemas,index,client,tokenizer,limit)
                        for checkpoint in [1,5,10,20,40]:
                            if checkpoint<=limit:
                                out=summarize(dataset,tasks[dataset],checkpoint)
                                assert all(v['completed']==len(tasks[dataset]) for v in out.values())
                    save(RUN/f'stage-{limit:02d}-complete.json',dict(rounds=limit))
            finally:
                await client.close()
        try:
            asyncio.run(run())
        finally:
            infra.stop(server)
        status('COMPLETED')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('FAILED', error=repr(exc))
        raise
