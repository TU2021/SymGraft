"""Select local candidate evidence from saved dialogue without an LLM."""
import ast
import copy
import json


def arguments(call):
    value=call.get('function',{}).get('arguments') or {}
    if isinstance(value,str):
        try:return json.loads(value)
        except ValueError:return {}
    return value if isinstance(value,dict) else {}


def code_key(code):
    try:
        tree=ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):node.body=node.body[1:]
        return ast.dump(tree,include_attributes=False)
    except (SyntaxError,TypeError):return str(code).strip()


def extract(packet):
    timeline=packet['observed_trajectory_messages']
    groups=[]
    for i,row in enumerate(timeline):
        if row.get('role')=='assistant':groups.append({'start':i,'end':i+1,'round':row.get('outer_round'),'names':set(c.get('function',{}).get('name') for c in (row.get('tool_calls') or []))})
        elif groups and row.get('role')=='tool' and row.get('outer_round')==groups[-1]['round']:groups[-1]['end']=i+1
    chosen={};links=[]
    def keep(index,reason):
        chosen.setdefault(index,set()).add(reason)
    for candidate in packet['selected_candidates']:
        key=code_key(candidate['code']);cid=candidate['candidate_id'];matched=[]
        for j,g in enumerate(groups):
            row=timeline[g['start']]
            if any(c.get('function',{}).get('name')=='equation_evaluator' and code_key(arguments(c).get('equation',''))==key for c in (row.get('tool_calls') or [])):matched.append(j)
        links.append({'candidate_id':cid,'matched_evaluation_groups':matched,'match_found':bool(matched)})
        for j in matched:
            g=groups[j];keep(j,f'{cid}:candidate_evaluation')
            preceding=[k for k in range(j) if groups[k]['round']==g['round']]
            for name in ['data_analyzer','search_experience']:
                eligible=[k for k in preceding if name in groups[k]['names']]
                if eligible:keep(eligible[-1],f'{cid}:nearest_preceding_{name}')
            previous=[k for k in preceding if 'equation_evaluator' in groups[k]['names']]
            if previous:keep(previous[-1],f'{cid}:neighboring_comparison_evaluation')
            # Retain immediate reaction text, and the first following analysis before another evaluation.
            following=[k for k in range(j+1,len(groups)) if groups[k]['round']==g['round']]
            if following:
                k=following[0]
                if timeline[groups[k]['start']].get('content'):keep(k,f'{cid}:immediate_reaction')
            for k in following:
                if 'equation_evaluator' in groups[k]['names']:break
                if 'data_analyzer' in groups[k]['names']:
                    keep(k,f'{cid}:following_analysis');break
    indexes=[];provenance=[]
    for j in sorted(chosen):
        g=groups[j]
        # Keep full call/return bundles, including any parallel tool calls in the selected assistant message.
        ids=list(range(g['start'],g['end']));indexes.extend(ids)
        provenance.append({'group':j,'outer_round':g['round'],'original_message_indexes':ids,'selection_reasons':sorted(chosen[j])})
    out={'problem':packet['problem'],'selected_candidates':copy.deepcopy(packet['selected_candidates']),
         'observed_trajectory_messages':[copy.deepcopy(timeline[i]) for i in indexes],
         'evidence_selection':{'method':'rule-based local call bundles; proximity is not proof of semantic relevance','candidate_matches':links,'bundles':provenance,'original_messages':len(timeline),'kept_messages':len(indexes)}}
    return out
