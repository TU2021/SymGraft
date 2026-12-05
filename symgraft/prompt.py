"""The single feature-proposal call replaces one of the 25 assistant responses."""
import json
import ast
from features import make_feature,digest,strip_amplitude,protected_parameters

SYSTEM='''You propose reusable executable nonlinear features for symbolic equation discovery.
Use only the supplied scientific problem, visible analysis, candidate equations and current feature list.
Propose zero to four complementary features worth testing numerically, rather than a complete fitted answer.
Expressions must use the provided input names, approved NumPy functions (np.sin, np.cos, np.exp,
np.log, np.sqrt, np.tanh, etc.), arithmetic, and literal params[0..9] for tunable internal parameters.
Do not include an outside amplitude coefficient: numerical combination search will fit amplitudes.
Give initial_parameters covering each referenced parameter index. These are initial guesses, not known truths.
Preserve variable meanings where useful. A familiar physical law is a hypothesis, not evidence.
Return only JSON: {"features": [{"expression": string, "initial_parameters": [number],
"motivation": string}]}. An empty feature list is allowed. Write in English.'''


def parse_proposal(content,names,task_id,outer):
    start,end=content.find('{'),content.rfind('}')
    value=json.loads(content[start:end+1]);items=value.get('features')
    if not isinstance(items,list) or len(items)>4:raise ValueError('Expected 0..4 features')
    valid=[];rejected=[]
    for i,item in enumerate(items):
        try:
            if not isinstance(item,dict):raise ValueError('Feature must be an object')
            values=item.get('initial_parameters',[])
            if not isinstance(values,list) or len(values)>10:raise ValueError('Invalid initial parameters')
            expr=item['expression']
            if not isinstance(expr,str) or len(expr)>1200:raise ValueError('Feature expression too long')
            node=ast.parse(expr,mode='eval').body
            expr=ast.unparse(ast.fix_missing_locations(strip_amplitude(node,protected_parameters(node))))
            scope=digest([task_id,outer,i,expr])
            f=make_feature(expr,names,values,scope,dict(kind='proposed',outer_round=outer,
                           motivation=str(item.get('motivation',''))[:700]))
            valid.append(f)
        except (ValueError,TypeError,IndexError,SyntaxError,KeyError) as e:
            rejected.append(dict(index=i,error=str(e)))
    return valid,rejected
