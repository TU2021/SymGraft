"""Ground candidate-bound paragraphs in observed traces, never in prior summaries."""
import hashlib
import json
import time
from task_notebook import token_count
from candidate_evidence_rules import extract
from compact_candidate_evidence import compact

SYSTEM = '''Write one short paragraph for each selected equation to help the next solver continue the search. Explain what the equation captures and, where supported by the trajectory, what remains unresolved or what change is worth testing next. Mention useful comparisons between the candidates when available.
Ground the comments in the supplied attempts and tool results. Distinguish observed problems from untested possibilities. Treat each equation as a candidate, not a proven optimum. Lower MSE or MAPE means better fit. Do not repeat the equation code or numerical scores. Use 50–100 words per equation.
Return a JSON object mapping each supplied candidate_id to its paragraph. Write in English.'''

SYSTEM += '\nMetric interpretation: fit_mape_fraction is a ratio, and fit_mape_percent is exactly 100 times that ratio. For example, a ratio of 0.903 means 90.3%, not 0.903%. A displayed MAPE of 0.141% is lower and therefore better than 0.671%. Lower MSE and lower MAPE indicate better fit. The supplied candidate_rank is ordered by fit MAPE, with rank 1 having the lowest MAPE among the selected candidates; do not confuse MSE ordering with MAPE ordering.\nDo not reproduce error numbers, percentages, fitted parameter values, or an accuracy target in the paragraphs: the next solver sees exact values next to each equation, rendered by the program. Use qualitative comparisons only when supported by the supplied values or tool results. Do not claim the optimizer failed to converge, a model overfits, or data imposes an accuracy limit unless the supplied diagnostics establish that claim. Focus on what the equations capture, remaining observed patterns, and useful next tests.'

def candidate_id(candidate):
    return hashlib.sha256(candidate['code'].encode()).hexdigest()[:16]


def packet_for(original, selected, record, folder):
    current=int(folder.name.split('-')[1])
    origins=sorted(set([current]+[c['outer_round'] for c in selected]))
    timeline=[]
    for n in origins:
        trace=record if n==current else json.loads((folder.parent/f'round-{n:02d}'/'solver-complete.json').read_text())
        for message in trace['messages'][2:]:
            row={k:message[k] for k in ['role','content','tool_calls','tool_call_id','name'] if message.get(k) is not None}
            timeline.append(dict(outer_round=n,**row))
    packet = {'problem':original['messages'][1]['content'],
            'selected_candidates':[dict(candidate_id=candidate_id(c),code=c['code'],fit_mse=c['mse'],fit_mape_fraction=c.get('mape'),fit_mape_percent=100*c['mape'] if c.get('mape') is not None else None,candidate_rank=i+1,params=c.get('params'),source_round=c['outer_round']) for i,c in enumerate(selected)],
            'observed_trajectory_messages':timeline}
    selected_packet = extract(packet)
    if not all(c['match_found'] for c in selected_packet['evidence_selection']['candidate_matches']):
        raise RuntimeError('Selected candidate evaluation missing from evidence')
    result, audit = compact(selected_packet)
    (folder/'evidence-selection.json').write_text(json.dumps(audit,indent=2))
    return result



async def reflect(original, selected, record, client, model, tokenizer, folder, save, seed):
    final=folder/'notebook.json'
    ids=[candidate_id(c) for c in selected]
    if final.exists():
        d=json.loads(final.read_text());assert set(d['notebook'])==set(ids)
        return d['notebook'],d['usage']
    usage={'prompt_tokens':0,'completion_tokens':0,'wall_seconds':0.,'attempts':0}
    if not ids:
        save(final,{'notebook':{},'usage':usage,'reason':'No selected candidates'})
        return {},usage
    packet=packet_for(original,selected,record,folder);truncations=[]
    def messages():return [{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(packet,ensure_ascii=False)}]
    while token_count(tokenizer,messages())>28000:
        fields=[]
        for i,event in enumerate(packet['relevant_events']):
            for j,tool in enumerate(event.get('tools',[])):
                result=tool.get('result')
                if isinstance(result,dict) and isinstance(result.get('output'),str):
                    fields.append((len(result['output']),i,j))
        if not fields or max(fields)[0]<1000:
            raise RuntimeError('Compact evidence exceeds context; essential code and numeric metrics are never cut')
        _,i,j=max(fields);result=packet['relevant_events'][i]['tools'][j]['result'];text=result['output'];keep=max(200,len(text)//4)
        result['output']=text[:keep]+'\n[Middle omitted by deterministic context limit]\n'+text[-keep:]
        truncations.append({'event':i,'tool':j,'original_characters':len(text),'kept_characters':2*keep})
    schema={'type':'object','properties':{k:{'type':'string'} for k in ids},'required':ids,'additionalProperties':False}
    request=dict(model=model,messages=messages(),temperature=.7,top_p=1.,max_completion_tokens=2048,seed=seed,response_format={'type':'json_schema','json_schema':{'name':'candidate_comments','strict':True,'schema':schema}})
    save(folder/'notebook-request.json',{'request':request,'truncations':truncations,'prompt_tokens_local':token_count(tokenizer,request['messages'])})
    start=time.monotonic()
    for attempt in range(3):
        response=await client.chat.completions.create(**dict(request,seed=seed+attempt),timeout=1200)
        save(folder/f'notebook-response-{attempt}.json',response.model_dump())
        u=response.usage.model_dump() if response.usage else {}
        for k in ['prompt_tokens','completion_tokens']:usage[k]+=u.get(k,0)
        usage['attempts']+=1
        try:
            comments=json.loads(response.choices[0].message.content)
            assert set(comments)==set(ids) and all(isinstance(x,str) and x.strip() for x in comments.values())
            assert response.choices[0].finish_reason!='length'
            comments={k:' '.join(v.split()) for k,v in comments.items()}
            usage['wall_seconds']=time.monotonic()-start
            save(final,{'notebook':comments,'usage':usage,'truncations':truncations,'kind':'candidate_comments'})
            return comments,usage
        except (ValueError,TypeError,AssertionError):
            if attempt==2:raise RuntimeError('Candidate comments failed format validation')
