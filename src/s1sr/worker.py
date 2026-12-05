"""Runs only inside a short-lived CPU Docker container; stdin contains this call's data."""
import contextlib
import io
import json
import sys
import numpy as np
from scipy.optimize import minimize
from s1sr.formula import compile_formula
from s1sr.metrics import metrics

class CappedOutput(io.StringIO):
    def write(self, text):
        if self.tell() + len(text) > 20000: raise ValueError('Analysis output limit reached')
        return super().write(text)

def work(payload):
    data = np.asarray(payload['fit_points'], dtype=float)
    if data.ndim != 2 or data.shape[1] < 2 or not np.isfinite(data).all(): raise ValueError('Invalid observations')
    if payload['mode'] == 'analyze':
        import scipy
        source = payload['code']
        if len(source)>24000: raise ValueError('Analysis code too long')
        # This branch is isolated by Docker, with no model/data/host mounts or network.
        buf = CappedOutput()
        code_stdin = io.StringIO(json.dumps(payload['fit_points']))
        old_stdin = sys.stdin
        try:
            sys.stdin = code_stdin
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(source, '<analysis>', 'exec'), {'np':np, 'scipy':scipy, 'data_list':payload['fit_points']})
        finally: sys.stdin = old_stdin
        return {'valid':True,'output':buf.getvalue()}
    fn = compile_formula(payload['code'], data.shape[1]-1)
    def predict(points, params):
        p = np.asarray(fn(*points[:,1:].T, params), dtype=float)
        if p.ndim == 0: p = np.full(len(points), float(p))
        if p.shape != (len(points),) or not np.isfinite(p).all(): raise ValueError('Invalid predictions')
        return p
    def loss(params):
        try:
            with np.errstate(all='ignore'): return metrics(data[:,0], predict(data,params))['mse']
        except (ValueError, ArithmeticError, IndexError): return 1e100
    method = payload.get('fit_method', 'original')
    if method not in {'original', 'mixed'}:
        raise ValueError('Unknown fit method')
    try:
        result = minimize(loss, np.ones(10), method='BFGS', options={'maxiter':1000})
        train = metrics(data[:,0], predict(data,result.x))
        output = {'valid':True, 'fit':train, 'params':result.x.tolist(), 'optimizer_success':bool(result.success), 'optimizer_message':str(result.message)}
    except (ValueError, ArithmeticError, IndexError, TypeError) as exc:
        if method == 'original':
            raise
        output = {'valid':False, 'error':str(exc)}
    if method == 'mixed':
        from s1sr.mixed_fit import refine_fit
        try:
            refined = refine_fit(payload['code'], data, output, payload.get('fit_policy'))
        except Exception as exc:
            if not output.get('valid'):
                raise
            refined = dict(valid=True, fit_diagnostics=dict(selected_method='original_bfgs',
                           fallback_reason=f'{type(exc).__name__}: {exc}'))
        if refined.get('fit_diagnostics', {}).get('selected_method') == 'original_bfgs':
            output['fit_diagnostics'] = refined['fit_diagnostics']
        else:
            output = refined
    if not output.get('valid'):
        return output
    if 'reward_points' in payload:
        points=np.asarray(payload['reward_points'],dtype=float)
        output['reward_eval']=metrics(points[:,0],predict(points,np.asarray(output['params'])))
    return output

def main():
    try:
        payload=json.load(sys.stdin); result=work(payload)
        print(json.dumps(result,allow_nan=False))
    except Exception as e:
        print(json.dumps({'valid':False,'error':f'{type(e).__name__}: {str(e)[:1500]}'}))

if __name__=='__main__': main()
