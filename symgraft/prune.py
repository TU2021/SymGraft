"""Bounded numerical pruning with visible-only parent/child preference."""
import ast,copy,math,time
from collections import Counter
import numpy as np
from features import resolve,param_index,digest,scalar_factor,normalize_seed_offsets
from s1sr.formula import compile_formula,validate

POLICY=dict(max_parents=2,max_children_per_parent=3,max_full_fits_per_round=6,
    absolute_nmse_tolerance=1e-10,relative_mse_tolerance=1e-4,
    absolute_mape_tolerance=1e-6,relative_mape_tolerance=1e-3)

def complexity(code,n_inputs):
    _,root=resolve(code,n_inputs)
    used={param_index(n) for n in ast.walk(root) if param_index(n) is not None}
    return (len(used),len(list(ast.walk(root))))

def signed_terms(root):
    if isinstance(root,ast.BinOp) and isinstance(root.op,ast.Add):
        return signed_terms(root.left)+signed_terms(root.right)
    if isinstance(root,ast.BinOp) and isinstance(root.op,ast.Sub):
        return signed_terms(root.left)+[ast.UnaryOp(op=ast.USub(),operand=t) for t in signed_terms(root.right)]
    return [copy.deepcopy(root)]

def scalar_collapse(root,values,input_names):
    counts=Counter(param_index(n) for n in ast.walk(root) if param_index(n) is not None)
    values=list(values);changes=[]
    class Merge(ast.NodeTransformer):
        def visit_BinOp(self,node):
            if isinstance(node.op,ast.Mult):
                for a,b in [(node.left,node.right),(node.right,node.left)]:
                    ids={param_index(n) for n in ast.walk(a) if param_index(n) is not None}
                    if (len(ids)>1 and scalar_factor(a) and all(counts[k]==1 for k in ids)
                            and any(isinstance(n,ast.Name) and n.id in input_names for n in ast.walk(b))):
                        value=float(eval(compile(ast.Expression(ast.fix_missing_locations(copy.deepcopy(a))),'<scalar>','eval'),
                                         {'__builtins__':{}},{'params':values}))
                        k=len(values);values.append(value);changes.append(dict(removed_parameters=sorted(ids),new_parameter=k))
                        coefficient=ast.Subscript(value=ast.Name(id='params',ctx=ast.Load()),slice=ast.Constant(k),ctx=ast.Load())
                        return ast.BinOp(left=coefficient,op=ast.Mult(),right=self.visit(copy.deepcopy(b)))
            return self.generic_visit(node)
    return Merge().visit(copy.deepcopy(root)),values,changes

def export_seeded(root,names,values):
    used=sorted({n.slice.value for n in ast.walk(root) if isinstance(n,ast.Subscript)
                and isinstance(n.value,ast.Name) and n.value.id=='params'})
    if len(used)>10:raise ValueError('Pruned export exceeds parameter limit')
    mapping={k:i for i,k in enumerate(used)}
    class Compact(ast.NodeTransformer):
        def visit_Subscript(self,n):
            k=n.slice.value
            return ast.parse(f'({float(values[k])!r} + params[{mapping[k]}] - 1.0)',mode='eval').body
    root=Compact().visit(copy.deepcopy(root))
    code='def equation('+', '.join(names+['params'])+'):\n    return '+ast.unparse(ast.fix_missing_locations(root))
    validate(code,len(names));return code

def deletion_proposals(parent,points,maximum=3):
    names,root=resolve(parent['code'],points.shape[1]-1)
    values=list(parent['params'])
    root,values=normalize_seed_offsets(root,values)
    terms=signed_terms(root);candidates=[]
    for i in range(len(terms)) if len(terms)>1 else []:
        remain=[copy.deepcopy(t) for j,t in enumerate(terms) if j!=i]
        child=remain[0]
        for term in remain[1:]:child=ast.BinOp(left=child,op=ast.Add(),right=term)
        try:
            code=export_seeded(child,names,values)
            fn=compile_formula(code,len(names))
            with np.errstate(all='ignore'):pred=np.asarray(fn(*points[:,1:].T,np.ones(10)),dtype=float)
            if pred.ndim==0:pred=np.full(len(points),float(pred))
            if pred.shape!=(len(points),) or not np.isfinite(pred).all():continue
            score=float(np.mean((pred-points[:,0])**2))
            candidates.append(dict(code=code,edit='remove_term',term_index=i,screen_mse=score,
                                   complexity=complexity(code,len(names))))
        except (ValueError,ArithmeticError,IndexError,TypeError):continue
    merged,v,changes=scalar_collapse(root,values,names)
    if changes:
        code=export_seeded(merged,names,v)
        candidates.append(dict(code=code,edit='merge_independent_amplitudes',changes=changes,
                               screen_mse=float(parent['mse']),complexity=complexity(code,len(names))))
    candidates.sort(key=lambda c:(c['screen_mse'],c['complexity']))
    unique={c['code']:c for c in candidates}
    return list(unique.values())[:maximum]

def equivalent_child(parent,child,points):
    policy=POLICY
    if not child.get('valid') or not isinstance(child.get('mse'),(float,int)):return False
    pm,cm=parent.get('mape'),child.get('mape')
    if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in [pm,cm,parent['mse'],child['mse']]):return False
    if complexity(child['code'],points.shape[1]-1)>=complexity(parent['code'],points.shape[1]-1):return False
    var=max(float(np.var(points[:,0])),1e-30)
    allowance=max(policy['absolute_nmse_tolerance']*var,policy['relative_mse_tolerance']*parent['mse'])
    mape_allowance=max(policy['absolute_mape_tolerance'],policy['relative_mape_tolerance']*pm)
    return bool(child['mse']<=parent['mse']+allowance and cm<=pm+mape_allowance)

def select_visible(pool,points):
    valid=[c for c in pool if c.get('valid') and isinstance(c.get('mse'),(int,float)) and math.isfinite(c['mse'])]
    if not valid:return None
    original=min(valid,key=lambda c:c['mse'])
    eligible=[c for c in valid if c.get('prune_accepted') and equivalent_child(original,c,points)]
    return min(eligible,key=lambda c:(complexity(c['code'],points.shape[1]-1),c['mse'])) if eligible else original

def prompt_view(pool,points):
    parents={c.get('prune_parent_hash') for c in pool if c.get('prune_accepted')}
    retained=[c for c in pool if digest(c['code']) not in parents]
    chosen=select_visible(pool,points)
    if chosen is not None and chosen['code'] not in {c['code'] for c in retained}:retained.append(chosen)
    return retained

def prune_one(parent,points,fit,outer_round,phase):
    started=time.monotonic();audit=[];children=[]
    for i,p in enumerate(deletion_proposals(parent,points)):
        result,diagnostic=fit(p['code'],phase+'-child-'+str(i))
        child=dict(code=p['code'],valid=bool(result.get('valid')),params=result.get('params'),
                   mse=result.get('fit',{}).get('mse'),mape=result.get('fit',{}).get('mape'),
                   outer_round=outer_round,origin='GR-prune',prune_parent_hash=digest(parent['code']),prune_edit=p['edit'])
        child['prune_accepted']=equivalent_child(parent,child,points) if child['valid'] else False
        audit.append(dict(proposal=p,valid=child['valid'],fit=result.get('fit'),params=result.get('params'),
                          accepted=child['prune_accepted'],error=result.get('error'),diagnostics=diagnostic))
        if child['valid']:children.append(child)
    return dict(children=children,audit=audit,parent_hash=digest(parent['code']),parent_code=parent['code'],
                parent_visible_mse=parent['mse'],full_fits=len(audit),seconds=time.monotonic()-started,policy=POLICY,
                input_scope='Visible fitting observations only')

