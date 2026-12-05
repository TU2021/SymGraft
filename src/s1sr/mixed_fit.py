"""STRIDE-style variable projection with the unchanged original BFGS as a floor.

Only fitting observations enter this module. AST classification is conservative,
and numerical affine checks guard the conditional least-squares decomposition.
"""
import hashlib
import time
import numpy as np
from scipy.optimize import minimize
from s1sr.formula import validate, compile_formula
from s1sr.metrics import metrics
from s1sr.parameter_roles import classify

POLICY = dict(restarts=4, ridge=1e-10, max_seconds=24.0,
              maxiter=400, maxfev=1600, max_evaluations=16000)


class BudgetExhausted(Exception):
    pass


def predict(fn, points, params):
    with np.errstate(all='ignore'):
        pred = np.asarray(fn(*points[:, 1:].T, params), dtype=float)
    if pred.ndim == 0:
        pred = np.full(len(points), float(pred))
    if pred.shape != (len(points),) or not np.isfinite(pred).all():
        raise ValueError('Invalid predictions')
    return pred


def refine_fit(code, points, baseline=None, policy=None):
    config = dict(POLICY, **(policy or {}))
    _, tree = validate(code, points.shape[1]-1)
    roles = classify(tree)
    fn = compile_formula(code, points.shape[1]-1)
    linear, nonlinear = roles['linear'], roles['nonlinear']
    y = points[:, 0]
    scale = max(float(np.var(y)), np.finfo(float).tiny)
    started = time.monotonic()
    calls = 0
    best = None
    if baseline and baseline.get('valid'):
        best = dict(params=np.asarray(baseline['params']), mse=baseline['fit']['mse'],
                    route='original_bfgs', success=baseline.get('optimizer_success', False))
    initial_mse = best['mse'] if best else None
    routes = []

    def evaluate(p):
        nonlocal calls
        if calls >= config['max_evaluations'] or time.monotonic()-started > config['max_seconds']:
            raise BudgetExhausted()
        calls += 1
        return predict(fn, points, p)

    def retain(p, pred, route):
        nonlocal best
        with np.errstate(all='ignore'):
            mse = float(np.mean((pred-y)**2))
        if np.isfinite(mse) and (best is None or mse < best['mse']):
            best = dict(params=p.copy(), mse=mse, route=route, success=True)
        return mse/scale if np.isfinite(mse/scale) else 1e100

    def conditional(q):
        # Preserve the original value of inactive parameters: dead assignments
        # may still execute and must not acquire new log(0)/division-by-zero errors.
        p = np.ones(10)
        p[nonlinear] = q
        p[linear] = 0
        bias = evaluate(p)
        if not linear:
            return p, bias
        columns = []
        for index in linear:
            probe = p.copy(); probe[index] = 1
            columns.append(evaluate(probe)-bias)
        design = np.column_stack(columns)
        for weights in [np.ones(len(linear)), np.linspace(-0.7, 1.3, len(linear))]:
            probe = p.copy(); probe[linear] = weights
            if not np.allclose(evaluate(probe), bias+design@weights, rtol=1e-8, atol=1e-9):
                raise ValueError('Conditional linearity check failed')
        norms = np.linalg.norm(design, axis=0)
        norms = np.where(norms > 1e-14, norms, 1.0)
        target = y-bias
        # Evaluate unregularized LS as well as STRIDE's tiny ridge; pick by the
        # unchanged fit MSE, so ridge cannot needlessly degrade an exact solution.
        solutions = [np.linalg.lstsq(design/norms, target, rcond=None)[0]/norms]
        augmented = np.vstack((design/norms, np.sqrt(config['ridge'])*np.diag(1/norms)))
        solutions.append(np.linalg.lstsq(augmented, np.r_[target, np.zeros(len(linear))], rcond=None)[0]/norms)
        options = []
        for weights in solutions:
            pp = p.copy(); pp[linear] = weights
            pred = evaluate(pp)
            options.append((float(np.mean((pred-y)**2)), pp, pred))
        _, p, pred = min(options, key=lambda x:x[0])
        return p, pred

    if not roles['uncertain']:
        if nonlinear:
            seed = int(hashlib.sha256(code.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            first = best['params'][nonlinear] if best else np.ones(len(nonlinear))
            starts = [first, np.zeros(len(nonlinear)),
                      rng.uniform(-0.5, 0.5, len(nonlinear)),
                      rng.uniform(-2, 2, len(nonlinear))][:config['restarts']]
        else:
            starts = [np.zeros(0)]
        for start in starts:
            route = 'mixed_powell' if nonlinear else 'linear_ls'
            def objective(q):
                try:
                    p, pred = conditional(q)
                    return retain(p, pred, route)
                except (ValueError, ArithmeticError, IndexError, TypeError, np.linalg.LinAlgError):
                    return 1e100
            try:
                if nonlinear:
                    result = minimize(objective, start, method='Powell',
                                      options=dict(maxiter=config['maxiter'], maxfev=config['maxfev'],
                                                   xtol=1e-6, ftol=1e-10))
                    routes.append(dict(route=route, success=bool(result.success), evaluations=int(result.nfev)))
                else:
                    p, pred = conditional(start)
                    retain(p, pred, route)
                    routes.append(dict(route=route, success=True))
            except BudgetExhausted:
                routes.append(dict(route=route, success=False, reason='mixed_budget_exhausted'))
                break
            except (ValueError, ArithmeticError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
                routes.append(dict(route=route, success=False, reason=str(exc)))
    diagnostics = dict(roles=roles, selected_method=best['route'] if best else None,
                       original_bfgs_mse=initial_mse, routes=routes, policy=config,
                       extra_evaluations=calls, extra_seconds=time.monotonic()-started)
    if best is None:
        return dict(valid=False, error='No finite fitted candidate', fit_diagnostics=diagnostics)
    return dict(valid=True, params=best['params'].tolist(), fit=metrics(y, predict(fn, points, best['params'])),
                optimizer_success=best['success'], optimizer_message='Optimization completed.',
                fit_diagnostics=diagnostics)
