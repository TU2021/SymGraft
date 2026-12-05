"""Task-local reflection: observed dialogue only, no references or hidden scores."""
import copy
import hashlib
import json
import time

SYSTEM = '''You are maintaining a working notebook for one scientific equation-discovery problem.
Update the previous notebook using the latest solver trajectory. Preserve useful findings, merge repeated points, and revise ideas contradicted by new evidence.
Write a concise, practical handoff for the next solver attempt, not a chronological transcript.
Include observations about the data or residuals; what attempted analyses or equations taught us; and a few concrete next steps. Distinguish observed findings from hypotheses. Numerical details are useful only when they affect a modeling decision. Candidate equations and fit errors are supplied separately to the next solver, so do not copy them at length.
Return one JSON object with three arrays of short English strings: observations, attempts_and_lessons, next_steps. Aim for at most 400 words in total. Empty arrays are acceptable when no useful finding exists.'''
SCHEMA = {'type':'object','properties':{k:{'type':'array','items':{'type':'string'}} for k in ['observations','attempts_and_lessons','next_steps']},'required':['observations','attempts_and_lessons','next_steps'],'additionalProperties':False}


def token_count(tokenizer, messages):
    ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
    if hasattr(ids,'keys'):ids=ids['input_ids']
    if hasattr(ids,'shape'):return int(ids.shape[-1])
    if ids and isinstance(ids[0],list):ids=ids[0]
    return len(ids)


def format_note(note):
    if note is None:return ''
    return '\n\n--- Working notebook from earlier attempts on this task ---\n'+json.dumps(note,ensure_ascii=False,indent=2)+'\nUse this notebook to continue the investigation. Test its hypotheses against the data.\n'


def make_packet(original, previous, record):
    # Explicit allowlist; never serialize the full task or terminal result.
    timeline=[]
    for m in record['messages'][2:]:
        row={k:copy.deepcopy(m[k]) for k in ['role','content','tool_calls','tool_call_id','name'] if m.get(k) is not None}
        timeline.append(row)
    return {'problem':original['messages'][1]['content'], 'previous_notebook':previous,
            'latest_trajectory':timeline}


async def reflect(original, previous, record, client, model, tokenizer, folder, save, seed):
    final=folder/'notebook.json'
    if final.exists():
        saved=json.loads(final.read_text())
        return saved['notebook'],saved['usage']
    packet=make_packet(original,previous,record)
    truncations=[]
    def messages():return [{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(packet,ensure_ascii=False)}]
    # Rare oversized tool output is shortened deterministically; all omissions are recorded.
    while token_count(tokenizer,messages())>28000:
        fields=[(len(str(row.get('content',''))),i) for i,row in enumerate(packet['latest_trajectory']) if row.get('content')]
        if not fields or max(fields)[0]<1000:raise RuntimeError('Reflection packet cannot fit context without losing essential structure')
        _,i=max(fields);text=packet['latest_trajectory'][i]['content'];keep=max(200,len(text)//4)
        packet['latest_trajectory'][i]['content']=text[:keep]+'\n[Middle omitted by deterministic context limit]\n'+text[-keep:]
        truncations.append({'timeline_index':i,'original_characters':len(text),'kept_characters':2*keep})
    request=dict(model=model,messages=messages(),temperature=.7,top_p=1.,max_completion_tokens=2048,seed=seed,
        response_format={'type':'json_schema','json_schema':{'name':'task_notebook','strict':True,'schema':SCHEMA}})
    save(folder/'notebook-request.json',{'request':request,'truncations':truncations,'prompt_tokens_local':token_count(tokenizer,request['messages'])})
    usage={'prompt_tokens':0,'completion_tokens':0,'wall_seconds':0.,'attempts':0}
    start=time.monotonic()
    for attempt in range(3):
        response=await client.chat.completions.create(**dict(request,seed=seed+attempt),timeout=1200)
        save(folder/f'notebook-response-{attempt}.json',response.model_dump())
        u=response.usage.model_dump() if response.usage else {}
        for k in ['prompt_tokens','completion_tokens']:usage[k]+=u.get(k,0)
        usage['attempts']+=1
        try:
            note=json.loads(response.choices[0].message.content)
            assert set(note)==set(SCHEMA['required'])
            assert all(isinstance(v,list) and all(isinstance(x,str) for x in v) for v in note.values())
            assert response.choices[0].finish_reason!='length'
            usage['wall_seconds']=time.monotonic()-start
            save(final,{'notebook':note,'usage':usage,'truncations':truncations})
            return note,usage
        except (ValueError,AssertionError,TypeError):
            if attempt==2:raise RuntimeError('Notebook format failed after three attempts')
