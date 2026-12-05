"""Conservative executable features and joint parameterized equation export."""
import ast
import copy
import hashlib
import json
import math
import numpy as np
from s1sr.formula import validate, compile_formula


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def param_index(node):
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'params':
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int) and 0 <= node.slice.value < 10:
            return node.slice.value
        raise ValueError('Only literal params[0..9] can be extracted')
    return None


def indices(node):
    return sorted({k for n in ast.walk(node) if (k := param_index(n)) is not None})


class Inline(ast.NodeTransformer):
    def __init__(self, bindings): self.bindings = bindings
    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.bindings:
            return copy.deepcopy(self.bindings[node.id])
        return node


def resolve(code, n_inputs):
    _, tree = validate(code, n_inputs)
    fn = tree.body[0]
    names = [a.arg for a in fn.args.args[:-1]]
    bindings = {}
    output = None
    for stmt in fn.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant): continue
        if isinstance(stmt, ast.Assign):
            value = Inline(bindings).visit(copy.deepcopy(stmt.value))
            for target in stmt.targets:
                if target.id in names: raise ValueError('Input reassignment not supported')
                bindings[target.id] = value
        elif isinstance(stmt, ast.Return):
            output = Inline(bindings).visit(copy.deepcopy(stmt.value)); break
        else: raise ValueError('Unsupported statement in feature extraction')
    if output is None: raise ValueError('No resolved return expression')
    if len(list(ast.walk(output))) > 1800: raise ValueError('Expanded expression too large')
    for n in ast.walk(output):
        if isinstance(n, ast.Name) and n.id not in set(names) | {'np', 'params', 'abs'}:
            raise ValueError('Unresolved name: ' + n.id)
    return names, output


def split_add(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return split_add(node.left) + split_add(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return split_add(node.operand)
    return [node]


def scalar_factor(node):
    """Recognize arithmetic coefficients such as 2*p or p+seed, without inputs."""
    if param_index(node) is not None:return True
    if isinstance(node,ast.Constant):return isinstance(node.value,(int,float))
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        return scalar_factor(node.operand)
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
        return scalar_factor(node.left) and scalar_factor(node.right)
    return False


def strip_amplitude(node, protected=()):
    node = copy.deepcopy(node)
    # A standalone outside coefficient can be replaced by the new joint amplitude.
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return strip_amplitude(node.operand, protected)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for amplitude, body in [(node.left, node.right), (node.right, node.left)]:
            if scalar_factor(amplitude) and not (set(indices(amplitude)) & (set(indices(body))|set(protected))):
                return strip_amplitude(body,protected)
            coefficient = amplitude.operand if isinstance(amplitude, ast.UnaryOp) else amplitude
            k = param_index(coefficient)
            if k is not None and k not in indices(body) and k not in protected:
                return strip_amplitude(body, protected)
            if isinstance(amplitude, ast.Constant) and isinstance(amplitude.value, (float, int)):
                return strip_amplitude(body, protected)
    return node


def normalize_seed_offsets(node, values):
    """Undo our generated seed+p-1 wrappers only when every occurrence agrees."""
    from collections import Counter
    counts = Counter(param_index(n) for n in ast.walk(node) if param_index(n) is not None)
    offsets = {}
    matches = Counter()
    def pattern(n):
        if (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub)
                and isinstance(n.right, ast.Constant) and n.right.value == 1.0
                and isinstance(n.left, ast.BinOp) and isinstance(n.left.op, ast.Add)
                and isinstance(n.left.left, ast.Constant)
                and isinstance(n.left.left.value, (int, float))):
            k = param_index(n.left.right)
            if k is not None:
                return k, float(n.left.left.value) - 1.0
        return None
    for n in ast.walk(node):
        p = pattern(n)
        if p:
            k, offset = p
            offsets.setdefault(k, set()).add(offset)
            matches[k] += 1
    eligible = {k: next(iter(v)) for k,v in offsets.items()
                if len(v)==1 and matches[k]==counts[k]}
    values = list(values)
    for k, offset in eligible.items():
        values[k] += offset
    class Undo(ast.NodeTransformer):
        def visit_BinOp(self, n):
            p = pattern(n)
            if p and p[0] in eligible:
                return copy.deepcopy(n.left.right)
            return self.generic_visit(n)
    return Undo().visit(copy.deepcopy(node)), values


def protected_parameters(root):
    """Preserve repeated/shared coefficients and parameters inside nonlinear bodies."""
    from collections import Counter
    counts = Counter(param_index(n) for n in ast.walk(root) if param_index(n) is not None)
    protected = {k for k,n in counts.items() if n>1}
    for term in split_add(root):
        protected.update(indices(strip_amplitude(term)))
    return protected


def make_feature(expr, names, values, scope, source):
    node = ast.parse(expr, mode='eval').body
    for item in ast.walk(node):
        if isinstance(item, ast.Name) and item.id not in set(names) | {'params','np','abs'}:
            raise ValueError('Unknown feature input: '+item.id)
    used = indices(node)
    mapping = {k:i for i,k in enumerate(used)}
    class Remap(ast.NodeTransformer):
        def visit_Subscript(self, n):
            k = param_index(n)
            if k is None: raise ValueError('Array subscripts not supported as features')
            return ast.Subscript(value=ast.Name(id='params', ctx=ast.Load()), slice=ast.Constant(mapping[k]), ctx=ast.Load())
    node = Remap().visit(node)
    expr = ast.unparse(ast.fix_missing_locations(node))
    code = 'def equation(' + ', '.join(names + ['params']) + '):\n    return ' + expr
    validate(code, len(names))
    seeds = [float(values[k]) for k in used]
    if not all(math.isfinite(v) for v in seeds): raise ValueError('Nonfinite parameter seed')
    structure = digest([expr, names])
    # Retain different fitted frequencies/shapes rather than deduplicating them away.
    fid = digest([structure, [round(x, 8) for x in seeds]])
    return dict(id=fid, structure_id=structure, expression=expr, names=names,
        initial_parameters=seeds, parameter_keys=[scope+':'+str(k) for k in used],
        sources=[source], expanded_nodes=len(list(ast.walk(node))))


def extract(candidate, n_inputs):
    names, root = resolve(candidate['code'], n_inputs)
    values = candidate.get('params') or [1.]*10
    scope = digest([candidate['code'], values])
    root, values = normalize_seed_offsets(root, values)
    protected = protected_parameters(root)
    source = dict(kind='historical', code_sha256=digest(candidate['code']), outer_round=candidate.get('outer_round'),
                  fit_mse=candidate.get('mse'), fit_mape=candidate.get('mape'))
    result = []
    for term in split_add(root):
        body = strip_amplitude(term, protected)
        if not any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(body)): continue
        result.append(make_feature(ast.unparse(body), names, values, scope, source))
    return names, result


def update_bank(bank, candidates, names, n_inputs):
    known = {f['id']:copy.deepcopy(f) for f in bank}
    rejected = []
    for c in candidates:
        if not c.get('valid'): continue
        try:
            signature, features = extract(c, n_inputs)
            if signature != names: raise ValueError('Different input signature')
            for f in features:
                if f['id'] in known:
                    for s in f['sources']:
                        if s not in known[f['id']]['sources']:known[f['id']]['sources'].append(s)
                else: known[f['id']] = f
        except (ValueError, SyntaxError, IndexError, TypeError) as exc:
            rejected.append(dict(code_sha256=digest(c.get('code','')), error=str(exc)))
    for name in names:
        f = make_feature(name,names,[], 'raw',dict(kind='raw'))
        known.setdefault(f['id'], f)
    return list(known.values()), rejected


def feature_values(f, points):
    code = 'def equation(' + ', '.join(f['names'] + ['params']) + '):\n    return ' + f['expression']
    fn = compile_formula(code,len(f['names']))
    params = np.ones(10); params[:len(f['initial_parameters'])]=f['initial_parameters']
    with np.errstate(all='ignore'):
        out = np.asarray(fn(*points[:,1:].T,params),dtype=float)
    if out.ndim == 0:out=np.full(len(points),float(out))
    if out.shape != (len(points),) or not np.isfinite(out).all():raise ValueError('Nonfinite feature column')
    return out


def seeded_node(f, registry):
    class Seed(ast.NodeTransformer):
        def visit_Subscript(self,node):
            k=param_index(node)
            if k is None:raise ValueError('Unsupported subscript')
            key=f['parameter_keys'][k]
            if key not in registry:registry[key]=len(registry)
            index=registry[key]
            # All-ones runtime initialization reproduces the historical fitted shape,
            # but the exported parameter remains free in the mixed joint refit.
            return ast.parse(f"({f['initial_parameters'][k]!r} + params[{index}] - 1.0)",mode='eval').body
    return Seed().visit(ast.parse(f['expression'],mode='eval').body)


def export_sum(features, coeff, intercept, names):
    registry={}; terms=[]
    for f,c in zip(features,coeff):
        if abs(c)<1e-14:continue
        body=ast.unparse(ast.fix_missing_locations(seeded_node(f,registry)))
        slot=len(registry);registry['amplitude:'+f['id']]=slot
        terms.append(f'({float(c)!r} * params[{slot}]) * ({body})')
    if abs(intercept)>1e-14:
        slot=len(registry);registry['intercept']=slot
        terms.append(f'({float(intercept)!r} * params[{slot}])')
    if len(registry)>10:raise ValueError('Joint parameter count exceeds original 10 slots')
    if not terms:raise ValueError('Empty combination')
    code='def equation('+', '.join(names+['params'])+'):\n    return '+' + '.join(terms)
    validate(code,len(names))
    return dict(code=code, feature_ids=[f['id'] for f in features], parameter_count=len(registry),
                parameter_registry=registry, route='sparse', expanded_nodes=len(list(ast.walk(ast.parse(code)))))


def export_pysr(expr, features, names):
    registry={};used=set();node=ast.parse(expr,mode='eval').body
    class Expand(ast.NodeTransformer):
        def visit_Name(self,n):
            if n.id.startswith('F') and n.id[1:].isdigit():
                i=int(n.id[1:]);used.add(i);return seeded_node(features[i],registry)
            raise ValueError('Unexpected PySR symbol: '+n.id)
        def visit_Constant(self,n):
            if isinstance(n.value,float):
                key='pysr_constant:'+repr(n.value)
                if key not in registry:registry[key]=len(registry)
                return ast.parse(f'({n.value!r} + params[{registry[key]}] - 1.0)',mode='eval').body
            return n
    node=Expand().visit(node)
    if len(registry)>10:raise ValueError('PySR export exceeds original parameter slots')
    code='def equation('+', '.join(names+['params'])+'):\n    return '+ast.unparse(ast.fix_missing_locations(node))
    validate(code,len(names))
    return dict(code=code,feature_ids=[features[i]['id'] for i in sorted(used)],
        parameter_count=len(registry),parameter_registry=registry,route='pysr',
        expanded_nodes=len(list(ast.walk(ast.parse(code)))))
