"""Conservative AST classification for conditional linear least squares."""
import ast
from dataclasses import dataclass, field


@dataclass
class Role:
    used: set = field(default_factory=set)
    nonlinear: set = field(default_factory=set)
    coupled: set = field(default_factory=set)


def combine(*roles):
    return Role(set().union(*(r.used for r in roles)),
                set().union(*(r.nonlinear for r in roles)),
                set().union(*(r.coupled for r in roles)))


def classify(tree, limit=10):
    env = {}
    uncertain = False

    def visit(node):
        nonlocal uncertain
        if isinstance(node, ast.Name):
            if node.id == 'params':
                uncertain = True
                return Role(set(range(limit)), set(range(limit)))
            return combine(env.get(node.id, Role()))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'params':
            try:
                index = ast.literal_eval(node.slice)
            except (ValueError, TypeError):
                index = None
            if isinstance(index, int) and not isinstance(index, bool):
                index = index if index >= 0 else limit + index
                if not 0 <= index < limit:
                    raise ValueError('Parameter index must be within the ten-parameter limit')
                return Role({index})
            uncertain = True
            return Role(set(range(limit)), set(range(limit)))
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            result = combine(left, right)
            if isinstance(node.op, ast.Mult):
                result.nonlinear |= left.used & right.used
                result.coupled |= {tuple(sorted((i, j))) for i in left.used for j in right.used if i != j}
            elif isinstance(node.op, ast.Div):
                result.nonlinear |= right.used
            elif isinstance(node.op, ast.Pow):
                if not isinstance(node.right, ast.Constant) or node.right.value != 1:
                    result.nonlinear |= result.used
            elif not isinstance(node.op, (ast.Add, ast.Sub)):
                result.nonlinear |= result.used
            return result
        if isinstance(node, ast.Call):
            args = [visit(n) for n in node.args] + [visit(k.value) for k in node.keywords]
            result = combine(*args)
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
            if name == 'where' and len(args) == 3:
                result.nonlinear |= args[0].used
            else:
                result.nonlinear |= result.used
            return result
        if isinstance(node, ast.IfExp):
            condition = visit(node.test)
            result = combine(condition, visit(node.body), visit(node.orelse))
            result.nonlinear |= condition.used
            return result
        return combine(*(visit(child) for child in ast.iter_child_nodes(node)))

    result = Role()
    for statement in tree.body[0].body:
        if isinstance(statement, ast.Assign):
            value = visit(statement.value)
            for target in statement.targets:
                env[target.id] = value
        elif isinstance(statement, ast.Return):
            result = visit(statement.value)
            break
    # Products with already nonlinear factors stay conditionally linear.
    nonlinear = set(result.nonlinear)
    for left, right in result.coupled:
        if left not in result.nonlinear and right not in result.nonlinear:
            nonlinear.update((left, right))
    return {'active': sorted(result.used), 'linear': sorted(result.used - nonlinear),
            'nonlinear': sorted(nonlinear), 'uncertain': uncertain}

