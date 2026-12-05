"""Project no-update rollout with original SR-Scientist online conversation semantics.

Uses project tools and unchanged score_episode. No trainer/optimizer is imported.
The old verl training adapter is separate: this does not certify long-context backprop.
"""
import argparse
import asyncio
import copy
import json
import time
from pathlib import Path
from openai import AsyncOpenAI
from s1sr.tool_runtime import execute_project_tool
from s1sr.reward import score_episode


def dump(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


async def run_episode(task, client, model, schemas, config, folder,
                      tool_executor=execute_project_tool, scorer=score_episode):
    messages = copy.deepcopy(task['messages'])
    require_final = config.get('final_submission', False)
    if require_final:
        messages[0]['content'] += (
            f"\n\nYou have at most {config['max_assistant_turns']} assistant responses. "
            "You may submit candidate equations to equation_evaluator at any time. "
            "Do not wait until you are certain an equation is correct: evaluation feedback can help you improve it. "
            "If the episode reaches the final assistant response, you must call equation_evaluator "
            "with your best-supported candidate, even if its accuracy is still uncertain. "
            "Do not call data_analyzer on that final response. You may finish earlier after evaluating a satisfactory candidate."
        )
    record = {'index': task['index'], 'task_id': task['task_id'], 'source': task['source'],
              'messages': messages, 'turns': [], 'tool_history': [], 'candidates': [],
              'finish_reason': None, 'training_updates': 0}
    if 'sample_index' in task:
        record['sample_index'] = task['sample_index']
    if 'seed' in config:
        record['sampling_seed'] = config['seed']
    path = Path(folder) / ('task-%02d.json' % task['index'])
    record['final_submission_enabled'] = require_final
    record['final_submission_compliant'] = None
    cumulative = 0
    for turn in range(1, config['max_assistant_turns'] + 1):
        final_turn = turn == config['max_assistant_turns']
        if require_final and final_turn:
            messages.append({'role': 'user', 'content':
                "This is your final assistant response. Based on the analysis and evaluations so far, "
                "call equation_evaluator with your best-supported candidate equation. "
                "Do not call data_analyzer, and do not provide only a textual description of the equation."})
        request = dict(model=model, messages=copy.deepcopy(messages), tools=schemas, n=1,
                       max_completion_tokens=config['max_completion_tokens'],
                       temperature=config['temperature'], top_p=config['top_p'])
        if 'seed' in config:
            request['seed'] = config['seed']
        if 'presence_penalty' in config:
            request['presence_penalty'] = config['presence_penalty']
        extras = {k: config[k] for k in ['top_k', 'min_p', 'repetition_penalty'] if k in config}
        if extras:
            request['extra_body'] = extras
        try:
            response = await client.chat.completions.create(**request, timeout=1200)
        except Exception as exc:
            record['finish_reason'] = 'api_error'
            record['error'] = repr(exc)
            dump(path, record)
            break
        choice = response.choices[0]
        msg = choice.message.model_dump()
        usage = response.usage.model_dump() if response.usage else {}
        cumulative += usage.get('completion_tokens', 0)
        entry = {'turn': turn, 'request': request, 'response': response.model_dump(),
                 'cumulative_completion_tokens': cumulative, 'executed_tool_calls': 0}
        record['turns'].append(entry)
        messages.append(msg)
        dump(path, record)
        if require_final and final_turn:
            names = [tc.function.name for tc in choice.message.tool_calls or []]
            record['final_submission_compliant'] = (
                choice.finish_reason == 'tool_calls' and bool(names)
                and all(name == 'equation_evaluator' for name in names)
            )
        # Preserve historical behavior when the opt-in final-submission policy is disabled.
        if choice.finish_reason != 'tool_calls':
            record['finish_reason'] = choice.finish_reason
            break
        if final_turn and not require_final:
            record['finish_reason'] = 'turn_limit'
            break
        if not choice.message.tool_calls:
            record['finish_reason'] = 'unparsed_tool_calls'
            break
        async def call(tc):
            args = json.loads(tc.function.arguments)
            start = time.monotonic()
            result, candidate = await tool_executor(tc.function.name, args, task['ground_truth']['fit_path'])
            return tc, args, result, candidate, time.monotonic() - start
        try:
            outputs = await asyncio.gather(*(call(tc) for tc in choice.message.tool_calls))
            for tc, args, result, candidate, elapsed in outputs:
                record['tool_history'].append({'turn': turn, 'tool': tc.function.name,
                     'tool_call_id': tc.id, 'arguments': args, 'result': result, 'elapsed_seconds': elapsed})
                if candidate is not None:
                    record['candidates'].append(candidate)
                # Tool output is context, with no shared 8192 budget and no extra 4096-char slicing.
                messages.append({'role': 'tool', 'tool_call_id': tc.id, 'name': tc.function.name,
                                 'content': json.dumps(result, ensure_ascii=False)})
                entry['executed_tool_calls'] += 1
        except Exception as exc:
            record['finish_reason'] = 'tool_error'
            record['error'] = repr(exc)
            break
        dump(path, record)
        if final_turn:
            record['finish_reason'] = 'turn_limit'
            break
    record['terminal'] = await asyncio.to_thread(scorer, record['candidates'], task['ground_truth'])
    record['total_completion_tokens'] = cumulative
    dump(path, record)
    return record


async def main(args):
    config = json.loads(Path(args.config).read_text())
    tasks = json.loads(Path(args.tasks).read_text())
    schemas = json.loads(Path(args.tools).read_text())
    assert config['training_updates'] == 0
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    folder = out / 'episodes'; folder.mkdir(exist_ok=True)
    client = AsyncOpenAI(api_key='EMPTY', base_url=args.model_url, max_retries=0)
    try:
        records = await asyncio.gather(*(run_episode(t, client, args.model, schemas, config, folder) for t in tasks))
        dump(out / 'results.json', records)
    finally:
        await client.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['config', 'tasks', 'tools', 'output', 'model', 'model-url']:
        p.add_argument('--'+name, required=True)
    asyncio.run(main(p.parse_args()))
