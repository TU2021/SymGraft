"""Restrict candidate functions to numerical code; never eval arbitrary metadata."""
import ast
import numpy as np

NP_FUNCTIONS = {'sin','cos','tan','arcsin','arccos','arctan','arctan2','sinh','cosh','tanh','exp','expm1','log','log1p','log10','sqrt','abs','absolute','power','square','maximum','minimum','clip','where','sign','zeros_like','ones_like','full_like'}
NP_CONSTANTS = {'pi','e','ndarray'}
ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.Expr, ast.Constant, ast.Name, ast.Load, ast.Store, ast.BinOp, ast.UnaryOp, ast.Call, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Compare, ast.BoolOp, ast.IfExp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.And, ast.Or, ast.BitAnd, ast.BitOr, ast.keyword)

def clean_code(code):
    if '```' in code:
        pieces = code.split('```')
        if len(pieces) != 3: raise ValueError('Expected one function code block')
        code = pieces[1]
        if code.startswith('python'): code = code[6:]
    return code.strip()

def _is_numpy_import(node):
    return (isinstance(node, ast.Import) and len(node.names) == 1
            and node.names[0].name == 'numpy' and node.names[0].asname == 'np')


def validate(code, n_inputs):
    code = clean_code(code)
    if len(code) > 24000: raise ValueError('Function too long')
    tree = ast.parse(code)
    # NumPy is already supplied by the runtime. Accept the conventional import
    # at module/function scope without executing an unrestricted import statement.
    tree.body = [node for node in tree.body if not _is_numpy_import(node)]
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef): raise ValueError('Expected def equation(...), optionally with import numpy as np')
    fn = tree.body[0]
    if any(_is_numpy_import(node) for node in fn.body) and any(arg.arg == 'np' for arg in fn.args.args):
        raise ValueError('Input argument np conflicts with the NumPy import')
    fn.body = [node for node in fn.body if not _is_numpy_import(node)]
    if fn.name != 'equation' or fn.decorator_list or fn.args.defaults or fn.args.kw_defaults or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs: raise ValueError('Use a plain equation function without decorators/defaults')
    if len(fn.args.args) != n_inputs + 1 or fn.args.args[-1].arg != 'params': raise ValueError('Function arguments must match input columns, followed by params')
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED): raise ValueError('Unsupported syntax: '+type(node).__name__)
        if isinstance(node, ast.Name) and (node.id.startswith('_') or '__' in node.id): raise ValueError('Private names forbidden')
        if isinstance(node, ast.Assign) and any(not isinstance(t, ast.Name) or t.id in {'np','params','equation'} for t in node.targets): raise ValueError('Only local scalar/array assignments allowed')
        if isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name) or node.value.id != 'np' or node.attr not in NP_FUNCTIONS | NP_CONSTANTS: raise ValueError('Only approved numpy attributes allowed')
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in {'abs'}: raise ValueError('Only approved numerical calls allowed')
            elif not isinstance(node.func, ast.Attribute) or node.func.attr not in NP_FUNCTIONS: raise ValueError('Unsupported function call')
    return code, tree

def compile_formula(code, n_inputs):
    code, tree = validate(code, n_inputs)
    namespace = {'__builtins__':{}, 'np':np, 'abs':np.abs}
    exec(compile(tree, '<equation>', 'exec'), namespace)
    return namespace['equation']
