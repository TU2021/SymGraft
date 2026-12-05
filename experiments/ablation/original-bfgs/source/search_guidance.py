"""Fit-only search guidance and approximate structure-diverse candidate selection."""
import ast
import copy
import hashlib
import json
import math
import re
import time
from compact_candidate_evidence import compact_code, function_docs

SYSTEM = '''You are preparing search guidance for the next equation-discovery episode.
Use the task description, evaluated candidates, recorded tool observations, and previous
guidance to identify the most useful unresolved modeling question.
Available actions: data_analyzer executes Python on the provided fitting points;
equation_evaluator fits the free parameters of a submitted equation using a fixed mixed
fitter. Recommend a data analysis or a change to the equation body. The evaluator's
optimizer settings stay fixed, and hidden evaluation points are unavailable.
Write one concise paragraph that identifies a candidate worth continuing, explains the
remaining issue using recorded observations, mentions relevant attempts already made,
proposes one concrete analysis or structural modification, and explains what result
would support keeping or abandoning that direction.
Prefer a useful next experiment over a chronological recap. Include readable expressions
when referring to candidates. Analyses that have not been executed are proposed checks.
An unmet error target alone does not establish insufficient data or near-optimality.
The next solver will see the equations and exact scores separately, so do not repeat
numerical metric values in this paragraph. Lower errors are better; MSE and MAPE are
separate metrics. No proof that a better solution is impossible is required. A failed
edit concerns that edit under the tested conditions, not global or practical optimality.
Keep proposed equations within ten free parameters. Model explanations are hypotheses
unless supported by tool results. Return only the paragraph in plain English.'''


def candidate_id(c):
    return 'E-' + hashlib.sha256(c['code'].encode()).hexdigest()[:16]


def structure_key(code):
    """Approximate syntax grouping, not a symbolic equivalence test."""
    try:
        tree = ast.parse(code)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'equation')
        inputs = {a.arg: 'x'+str(i) for i,a in enumerate(fn.args.args) if a.arg != 'params'}
        bindings = {}
        class Canonical(ast.NodeTransformer):
            def visit_Subscript(self, n):
                if isinstance(n.value, ast.Name) and n.value.id == 'params':
                    return ast.Name(id='COEFFICIENT', ctx=ast.Load())
                return self.generic_visit(n)
            def visit_Name(self, n):
                if n.id in bindings:
                    return copy.deepcopy(bindings[n.id])
                return ast.Name(id=inputs.get(n.id,n.id),ctx=ast.Load())
            def visit_BinOp(self,n):
                n=self.generic_visit(n)
                if isinstance(n.op,(ast.Add,ast.Mult)):
                    items=[]
                    def collect(x):
                        if isinstance(x,ast.BinOp) and type(x.op)==type(n.op):
                            collect(x.left);collect(x.right)
                        else:items.append(x)
                    collect(n)
                    items.sort(key=lambda x:ast.dump(x,include_attributes=False))
                    value=items[0]
                    for x in items[1:]:value=ast.BinOp(left=value,op=type(n.op)(),right=x)
                    return value
                return n
        canon=Canonical()
        value=None
        for n in fn.body:
            if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str):continue
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
                bindings[n.targets[0].id]=canon.visit(copy.deepcopy(n.value))
            elif isinstance(n,ast.Return):value=canon.visit(copy.deepcopy(n.value))
            else:
                # General Python control flow remains a distinct full-code structure.
                return 'general:'+ast.dump(ast.parse(compact_code(code)['code']),include_attributes=False)
        if value is None:raise ValueError('No return expression')
        return ast.dump(value,include_attributes=False)
    except (SyntaxError,ValueError,StopIteration,TypeError):
        return 'unparsed:'+code.strip()


def select(pool, diverse=False):
    valid=sorted((c for c in pool if isinstance(c.get('mape'),(int,float))
                  and math.isfinite(c['mape'])),key=lambda c:c['mape'])
    chosen=[];last=float('-inf');seen=set()
    for c in valid:
        key=structure_key(c['code'])
        keep=(key not in seen) if diverse else c['mape']-last >= .005
        if keep:
            chosen.append(c);seen.add(key);last=c['mape']
        if len(chosen)==3:break
    return chosen


def format_memory(note):
    if not note:return ''
    return ('\n\n--- Search Guidance from Previous Episodes ---\n'+note+
            '\nUse this guidance as a possible starting direction. Check it against the data '
            'and tool results, and change direction when appropriate.\n--- End Search Guidance ---\n')


def events_from_record(record):
    """Extract actual model text and tool operations/results; no hidden terminal fields."""
    outputs={(x['turn'],x['tool_call_id']):x for x in record['tool_history']}
    events=[]
    for row in record['turns']:
        msg=row['response']['choices'][0]['message']
        event={'turn':row['turn'],'analysis':msg.get('content') or '', 'tools':[]}
        for call in msg.get('tool_calls') or []:
            item=outputs.get((row['turn'],call['id']))
            if item is None:raise ValueError('Unpaired executed tool call')
            args=item['arguments'];result=item['result'];name=item['tool']
            if name=='equation_evaluator':
                operation=compact_code(args.get('equation',''))
                result={k:copy.deepcopy(v) for k,v in result.items() if k in
                        ['valid','fit','params','error','optimizer_success','optimizer_message']}
                fit=result.get('fit',{})
                if isinstance(fit,dict) and isinstance(fit.get('mape'),(int,float)):
                    fit['mape_percent']=100*fit.pop('mape')
            elif name=='data_analyzer':operation=compact_code(args.get('code',''),analysis=True)
            else:raise ValueError('Unexpected tool in no-bank evaluation')
            event['tools'].append(dict(tool=name,operation=operation,result=result))
        if event['analysis'] or event['tools']:events.append(event)
    return events


async def reflect(original,selected,record,previous,client,model,tokenizer,folder,save,seed):
    final=folder/'notebook.json'
    previous_hash=hashlib.sha256((previous or '').encode()).hexdigest()
    if final.exists():
        cached=json.loads(final.read_text())
        if cached['previous_memory_sha256']!=previous_hash:raise ValueError('Changed previous guidance')
        return cached['notebook'],cached['usage']
    events=events_from_record(record)
    problem=original['messages'][1]['content'].split('Follow these steps')[0].strip()
    variables={}
    for c in selected:variables.update(function_docs(c['code']))
    packet=dict(task=problem,variable_descriptions=variables,max_free_parameters=10,previous_guidance=previous,
                selected_candidates=[dict(candidate_id=candidate_id(c),
                    **compact_code(c['code']),params=c.get('params'),fit_mse=c['mse'],
                    fit_mape_percent=100*c['mape'],
                    source_round=c.get('outer_round')) for c in selected],
                recorded_events=copy.deepcopy(events))
    def messages():return [{'role':'system','content':SYSTEM},
                          {'role':'user','content':json.dumps(packet,ensure_ascii=False)},
                          {'role':'user','content':'Write one paragraph proposing ONE next experiment. Do not repeat numerical error values or target-status claims: exact scores are displayed separately. Do not conclude optimality or impossibility. A failed edit means keeping the parent and trying another direction. Prefer a test not already recorded, or explain what will differ in a repeated test.'}]
    def count():return len(tokenizer.apply_chat_template(messages(),tokenize=True,add_generation_prompt=True))
    original_tokens=count();omitted=[]
    # Context-capacity fallback only: preserve selected candidates and previous guidance.
    while count()+4096>32768 and packet['recorded_events']:
        event=packet['recorded_events'].pop(0);omitted.append(event['turn'])
    if omitted:packet['omitted_event_turns']=omitted
    if count()+4096>32768:raise ValueError('Task and guidance exceed model context capacity')
    save(folder/'guidance-input-events.json',events)
    save(folder/'memory-context-audit.json',dict(original_tokens=original_tokens,
        input_tokens=count(),omitted_event_turns=omitted,context_limit=32768,generation_reserve=4096))
    request=dict(model=model,messages=messages(),temperature=.7,top_p=1.,max_completion_tokens=4096,seed=seed)
    save(folder/'notebook-request.json',request)
    usage=dict(prompt_tokens=0,completion_tokens=0,wall_seconds=0.,attempts=0)
    start=time.monotonic()
    for attempt in range(3):
        response=await client.chat.completions.create(**dict(request,seed=seed+attempt),timeout=1200)
        save(folder/f'notebook-response-{attempt}.json',response.model_dump())
        raw=response.usage.model_dump() if response.usage else {}
        for key in ['prompt_tokens','completion_tokens']:usage[key]+=raw.get(key,0)
        usage['attempts']+=1
        note=response.choices[0].message.content
        bad_recap=isinstance(note,str) and bool(re.search(r'\d(?:[\d.eE+−-]*)(?:\s*%|\s+percent)|\b(?:MAPE|MSE|NMSE)\s*(?:of|=|:|is)?\s*[\d.]|(?:near[- ]optimal|practical optimality|(?:model|equation|candidate|solution) (?:is|has reached) (?:the )?optimal|(?:target|accuracy) (?:is|may be) unattainable)',note,re.I))
        if bad_recap:
            save(folder/f'guidance-format-rejection-{attempt}.json',dict(reason='Numerical score recap or unsupported optimality language; requesting an action-only paragraph',response=note))
            request['messages']=messages()+[{'role':'assistant','content':note},{'role':'user','content':'Rewrite as one next-experiment paragraph. Remove all numerical error recaps and any claim of optimality or unattainability. Keep the candidate structure, observed comparisons, proposed action, and how its result changes the next search direction.'}]
        if isinstance(note,str) and note.strip() and response.choices[0].finish_reason!='length' and (not bad_recap or attempt==2):
            note=' '.join(note.split());usage['wall_seconds']=time.monotonic()-start
            save(final,dict(notebook=note,usage=usage,kind='candidate_bound_search_guidance',
                previous_memory_sha256=previous_hash,format_warning=bool(bad_recap),selected_candidate_ids=[candidate_id(c) for c in selected]))
            return note,usage
    raise RuntimeError('Search guidance failed response validation')
