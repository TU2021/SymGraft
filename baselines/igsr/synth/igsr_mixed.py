"""Use the frozen SymGraft fitter after native IGSR influence pruning."""
import ast
import copy
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np

MAX_PARAMETERS = 10


def numeric_sites(tree):
    """Lift constants in function arguments and offsets, leaving powers and outer scales fixed."""
    sites = []

    def visit(node, eligible=False):
        if isinstance(node, ast.Constant):
            if eligible and type(node.value) in (int, float) and np.isfinite(node.value):
                sites.append(node)
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            visit(node.left, eligible)
            return
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            for index, arg in enumerate(node.args):
                if name in {"power", "pow"} and index == 1:
                    continue
                visit(arg, True)
            return
        is_offset = isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub))
        for child in ast.iter_child_nodes(node):
            visit(child, eligible or is_offset)

    visit(tree)
    return sites


def fit_code(terms, input_names, weights, bias, has_intercept):
    if len(terms) + has_intercept > MAX_PARAMETERS:
        raise ValueError("native basis exceeds the shared ten-parameter limit")
    trees = [ast.parse(term.replace("numpy.", "np."), mode="eval") for term in terms]
    next_slot = len(terms) + has_intercept
    sites = [site for group in zip_longest(*(numeric_sites(tree) for tree in trees))
             for site in group if site is not None]
    def location(node):
        return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset

    class Bind(ast.NodeTransformer):
        def __init__(self, bindings, params):
            self.bindings = bindings
            self.params = params

        def visit_Constant(self, node):
            index = self.bindings.get(location(node))
            if index is None:
                return node
            if self.params is None:
                return ast.parse(f"({float(node.value)!r} + (params[{index}] - 1.0))", mode="eval").body
            return ast.Constant(float(node.value) + (float(self.params[index]) - 1.0))

    by_identity = {id(node): next_slot + i
                   for i, node in enumerate(sites[:MAX_PARAMETERS - next_slot])}
    bindings = [{location(node): by_identity[id(node)] for node in numeric_sites(tree)
                 if id(node) in by_identity} for tree in trees]
    terms_code = [ast.unparse(Bind(slots, None).visit(copy.deepcopy(tree)))
                  for tree, slots in zip(trees, bindings)]
    offset = f"({bias!r} + (params[{len(terms)}] - 1.0))" if has_intercept else repr(bias)
    summands = [f"({float(w)!r} + (params[{i}] - 1.0)) * ({term})"
                for i, (w, term) in enumerate(zip(weights, terms_code))]
    code = f"def equation({', '.join([*input_names, 'params'])}):\n    return {offset} + " + " + ".join(summands)

    def export(params):
        rendered = [ast.unparse(Bind(slots, params).visit(copy.deepcopy(tree)))
                    for tree, slots in zip(trees, bindings)]
        fitted_weights = weights + (np.asarray(params[:len(weights)]) - 1.0)
        fitted_bias = bias + (float(params[len(weights)]) - 1.0) if has_intercept else bias
        return rendered, fitted_weights, fitted_bias

    return code, export, len(by_identity)


def install(method, audit_dir):
    """Retain native pruning and ranking, using mixed fits for surviving candidates."""
    from s1sr.formula import compile_formula
    from s1sr.worker import work

    native = method.train_and_evaluate
    audit_path = Path(audit_dir) / "mixed-fit-audit.jsonl"

    def fit(cfg, terms, data, y, data_eval, y_eval):
        fallback = native(cfg, terms, data, y, data_eval, y_eval)
        reg = fallback[0]
        names = list(data)
        points = np.column_stack([next(iter(y.values())), *(data[name] for name in names)])
        weights = np.asarray(reg.coef_, dtype=float)
        has_intercept = bool(getattr(reg, "fit_intercept", False))
        bias = float(np.asarray(getattr(reg, "intercept_", 0.0)).reshape(-1)[0])
        event = dict(terms=list(terms), accepted=False)
        try:
            if weights.shape not in {(len(terms),), (1, len(terms))}:
                raise ValueError(f"expected a single native output, got {weights.shape}")
            code, export, lifted = fit_code(terms, names, weights.reshape(-1), bias, has_intercept)
            fn = compile_formula(code, len(names))
            native_prediction = np.asarray(reg.predict(method.DesignMatrix.from_terms(terms, data).phi)).reshape(-1)
            original = np.asarray(fn(*points[:, 1:].T, np.ones(MAX_PARAMETERS))).reshape(-1)
            if not np.allclose(original, native_prediction, rtol=1e-8, atol=1e-10):
                raise ValueError("parameterization changed the native candidate at initialization")
            event.update(lifted_constants=lifted, native_fit_mse=float(np.mean((native_prediction - points[:, 0]) ** 2)))
            result = work(dict(mode="fit", fit_method="mixed", code=code, fit_points=points.tolist()))
            if not result.get("valid"):
                raise ValueError(result.get("error") or "mixed fit returned no finite candidate")
            event.update(mixed_fit_mse=result["fit"]["mse"], diagnostics=result["fit_diagnostics"])
            if event["mixed_fit_mse"] <= event["native_fit_mse"]:
                fitted_terms, new_weights, new_bias = export(result["params"])
                previous_weights, previous_bias = reg.coef_, getattr(reg, "intercept_", 0.0)
                reg.coef_ = new_weights.reshape(weights.shape)
                reg.intercept_ = (float(new_bias) if np.ndim(previous_bias) == 0
                                  else np.full(np.shape(previous_bias), new_bias))
                try:
                    check = np.asarray(reg.predict(method.DesignMatrix.from_terms(fitted_terms, data).phi)).reshape(-1)
                    expected = fn(*points[:, 1:].T, np.asarray(result["params"]))
                    if not np.allclose(check, expected, rtol=1e-8, atol=1e-10):
                        raise ValueError("frozen mixed-fit export mismatch")
                    scored = method.evaluate(fitted_terms, data_eval, y_eval, reg)
                except Exception:
                    reg.coef_, reg.intercept_ = previous_weights, previous_bias
                    raise
                terms[:] = fitted_terms
                event.update(accepted=True, fitted_terms=fitted_terms)
                return reg, *scored
            return fallback
        except (ValueError, ArithmeticError, SyntaxError, TypeError, NameError, np.linalg.LinAlgError) as error:
            event["fallback"] = str(error)
            return fallback
        finally:
            with audit_path.open("a") as f:
                f.write(json.dumps(event, default=str, allow_nan=False) + "\n")

    method.train_and_evaluate = fit
