"""General syntax and protocol cleanup; never summarize scientific content with an LLM."""
import ast
import copy
import json
import re
from candidate_evidence_rules import code_key, arguments


def function_docs(code):
    try:
        tree=ast.parse(code);docs={}
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                for line in (ast.get_docstring(node) or '').splitlines():
                    match=re.match(r'\s*([A-Za-z_]\w*)\s*:\s*(.+)',line)
                    if match and match[1] not in ['Args','Return','Returns','params']:docs[match[1]]=match[2]
        return docs
    except SyntaxError:return {}


def compact_code(code, analysis=False):
    try:tree=ast.parse(code)
    except (SyntaxError,TypeError):return {'code':code,'cleanup':'parse failed; kept original'}
    bindings=[];input_names=set();body=[]
    for node in tree.body:
        removed=False
        if analysis and isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id;value=node.value
            if isinstance(value,ast.Call):
                call=ast.unparse(value.func)
                if call=='sys.stdin.read':input_names.add(name);removed=True
                elif call=='json.loads' and value.args and isinstance(value.args[0],ast.Name) and value.args[0].id in input_names:bindings.append(name);removed=True
                elif call=='json.load' and value.args and ast.unparse(value.args[0])=='sys.stdin':bindings.append(name);removed=True
        if not removed:body.append(node)
    tree.body=body
    for node in ast.walk(tree):
        if hasattr(node,'body') and isinstance(node.body,list) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):node.body=node.body[1:] or [ast.Pass()]
    names={node.id for node in ast.walk(tree) if isinstance(node,ast.Name)}
    filtered=[]
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            aliases=[a for a in node.names if (a.asname or a.name.split('.')[0]) in names or a.name=='*']
            if not aliases:continue
            node.names=aliases
        filtered.append(node)
    tree.body=filtered;ast.fix_missing_locations(tree)
    result={'code':ast.unparse(tree)}
    if bindings:result['dataset_binding']={name:'Original tool input data, preloaded without the omitted stdin/JSON boilerplate.' for name in bindings}
    return result


def compact_params(code, params):
    if params is None:return None
    try:tree=ast.parse(code)
    except SyntaxError:return params
    parents={child:node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)};used=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Name) and node.id=='params':
            par=parents.get(node)
            if not isinstance(par,ast.Subscript) or par.value is not node or not isinstance(par.slice,ast.Constant) or not isinstance(par.slice.value,int):return params
            used.add(par.slice.value)
    if not used:return {}
    if any(i<0 or i>=len(params) for i in used):return params
    return {str(i):params[i] for i in sorted(used)}


def compact(packet):
    registry={};equations=[]
    def eqref(code):
        key=code_key(code)
        if key not in registry:
            ref=f'E{len(registry)+1}';registry[key]=ref;equations.append({'equation_ref':ref,**compact_code(code)})
        return registry[key]
    candidates=[];variables={}
    for c in packet['selected_candidates']:
        variables.update(function_docs(c['code']));row={k:copy.deepcopy(v) for k,v in c.items() if k not in ['code','params']}
        row['equation_ref']=eqref(c['code']);row['used_parameters']=compact_params(c['code'],c.get('params'));candidates.append(row)
    problem=packet['problem'];boundary=re.search(r'(?im)^\s*(?:follow these steps|follow the steps below|instructions\s*:)',problem)
    if boundary:problem=problem[:boundary.start()].strip()
    events=[];messages=packet['observed_trajectory_messages']
    for index,row in enumerate(messages):
        if row.get('role')!='assistant':continue
        text=(row.get('content') or '').strip();calls=row.get('tool_calls') or [];event={'source_round':row.get('outer_round')}
        if text:event['analysis']=text
        outputs=[]
        for call in calls:
            name=call.get('function',{}).get('name');args=copy.deepcopy(arguments(call));item={'tool':name}
            if name=='equation_evaluator' and isinstance(args.get('equation'),str):
                item['equation_ref']=eqref(args.pop('equation'))
            elif name=='data_analyzer' and isinstance(args.get('code'),str):item['analysis_operation']=compact_code(args.pop('code'),analysis=True)
            if args:item['arguments']=args
            matches=[m for m in messages[index+1:] if m.get('role')=='tool' and m.get('tool_call_id')==call.get('id') and m.get('outer_round')==row.get('outer_round')]
            if not matches:raise ValueError(f'Missing tool result for {call.get("id")}')
            value=matches[0].get('content')
            try:value=json.loads(value)
            except (TypeError,ValueError):pass
            if name=='equation_evaluator' and isinstance(value,dict):
                value=copy.deepcopy(value);params=value.pop('params',None)
                if params is not None:value['used_parameters']=compact_params(arguments(call).get('equation',''),params)
                fit=value.get('fit',{})
                if isinstance(fit,dict) and isinstance(fit.get('mape'),(int,float)):fit['mape_percent']=100*fit['mape']
            elif name=='search_experience' and isinstance(value,dict):
                value=copy.deepcopy(value)
                for card in value.get('experiences',[]):
                    card.pop('similarity',None);card.pop('retrieval_text',None)
            item['result']=value;outputs.append(item)
        if outputs:event['tools']=outputs
        if 'analysis' in event or outputs:events.append(event)
    out={'task':problem,'variables':variables,'selected_candidates':candidates,'equations':equations,'relevant_events':events}
    audit={'task_instruction_block_removed':bool(boundary),'input_message_count':len(messages),'event_count':len(events),'equation_definitions':len(equations),'selection':packet.get('evidence_selection',{})}
    return out,audit
