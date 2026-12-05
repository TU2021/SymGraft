"""Update one task-level working paragraph with the same frozen solver model."""
import hashlib
import json
import time
from search_event_memory import SearchMemory

SYSTEM = '''Prepare a concise handover so the next search round can continue from the work already done.

Use the previous handover, this round's interaction history, and the supplied candidate records. Summarize the main search path, important analysis findings, and what the key attempts actually changed. Preserve useful earlier findings, merge repeated attempts, and revise statements affected by new results.

Write one compact paragraph in plain English. Keep the context and conditions needed to understand the experience. When the history suggests a useful next test, mention it briefly; otherwise do not invent a plan or a general lesson.

Use readable structural descriptions. Briefly restating formulas, parameters, or scores is fine when useful. Distinguish MSE from MAPE when comparing outcomes. Describe the best candidate as the best found among the attempts made so far. When the target remains unmet, report that the current attempts have not reached it; unsuccessful fitting alone does not establish data limitations, noise, an accuracy ceiling, or near-optimality.

Return JSON with one field: working_memory.'''


def candidate_id(candidate):
    return 'E-' + hashlib.sha256(candidate['code'].encode()).hexdigest()[:16]


def format_memory(note):
    if not note:
        return ''
    return '\n\n--- Working Memory from Previous Search ---\n' + note + '\n--- End Working Memory ---\n'


async def reflect(original, selected, record, previous, client, model, tokenizer, folder, save, seed):
    final = folder / 'notebook.json'
    if final.exists():
        result = json.loads(final.read_text())
        if result.get('previous_memory_sha256') != hashlib.sha256((previous or '').encode()).hexdigest():
            raise ValueError('Cached memory has a different predecessor')
        return result['notebook'], result['usage']
    packet = dict(problem=original['messages'][1]['content'], previous_working_memory=previous,
        selected_candidates=[dict(candidate_id=candidate_id(c), code=c['code'], params=c.get('params'),
            fit_mse=c['mse'], fit_mape_fraction=c.get('mape'),
            fit_mape_percent=100*c['mape'] if c.get('mape') is not None else None,
            rank=i+1, source_round=c.get('outer_round')) for i, c in enumerate(selected)])
    base = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps(packet, ensure_ascii=False)}]
    archive = SearchMemory(folder / 'round-events', original['task_id'])
    archive.ingest(record, folder.name)
    def count(messages, tools):
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(tokenizer.encode(rendered, add_special_tokens=False))
    final_instruction = {'role': 'user', 'content': 'Write the concise handover paragraph from the supplied records. Formula and score recaps are allowed. Describe unresolved fitting as an open search problem, and keep any proposed explanation separate from observed results. Return only the working_memory JSON.'}
    instruction_tokens = len(tokenizer.encode(final_instruction['content'], add_special_tokens=False)) + 64
    messages, events, audit = archive.build(base, count, 32768, 4096 + instruction_tokens)
    archive.export(folder / 'round-events.jsonl')
    archive.db.close()
    messages.append(final_instruction)
    audit['final_tokens_with_instruction'] = count(messages, None)
    if count(messages, None) + 4096 > 32768:
        raise ValueError('Final memory instruction exceeds context capacity')
    save(folder / 'memory-input-events.json', events)
    save(folder / 'memory-context-audit.json', audit)
    # Candidate code and previous memory are never silently cut. If the base
    # cannot fit, SearchMemory raises before a generation request is sent.
    schema = {'type': 'object', 'properties': {'working_memory': {'type': 'string'}},
              'required': ['working_memory'], 'additionalProperties': False}
    request = dict(model=model, messages=messages, temperature=.7, top_p=1.,
        max_completion_tokens=4096, seed=seed,
        response_format={'type': 'json_schema', 'json_schema': {'name': 'round_working_memory', 'strict': True, 'schema': schema}})
    save(folder / 'notebook-request.json', dict(request=request, prompt_tokens_local=count(messages, None)))
    usage = dict(prompt_tokens=0, completion_tokens=0, wall_seconds=0., attempts=0)
    start = time.monotonic()
    for attempt in range(3):
        response = await client.chat.completions.create(**dict(request, seed=seed+attempt), timeout=1200)
        save(folder / f'notebook-response-{attempt}.json', response.model_dump())
        raw = response.usage.model_dump() if response.usage else {}
        for key in ['prompt_tokens', 'completion_tokens']:
            usage[key] += raw.get(key, 0)
        usage['attempts'] += 1
        try:
            value = json.loads(response.choices[0].message.content)
            assert set(value) == {'working_memory'}
            note = value['working_memory']
            assert isinstance(note, str) and note.strip()
            assert response.choices[0].finish_reason != 'length'
            note = ' '.join(note.split())
            usage['wall_seconds'] = time.monotonic()-start
            save(final, dict(notebook=note, usage=usage, kind='concise_search_handover',
                previous_memory_sha256=hashlib.sha256((previous or '').encode()).hexdigest(),
                selected_candidate_ids=[candidate_id(c) for c in selected]))
            return note, usage
        except (AssertionError, ValueError, TypeError):
            if attempt == 2:
                raise RuntimeError('Working memory failed response validation')
