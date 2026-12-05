"""Shared project tool execution for training and inference; feedback/reward unchanged."""
import asyncio
import numpy as np
from s1sr.executor import execute
from s1sr.formula import clean_code

async def execute_project_tool(name, parameters, fit_path):
    if name not in {'data_analyzer', 'equation_evaluator'}:
        return {'valid': False, 'error': 'Unknown tool: '+name}, None
    mode = 'analyze' if name == 'data_analyzer' else 'fit'
    key = 'code' if mode == 'analyze' else 'equation'
    code = parameters.get(key, '')
    if not isinstance(code, str):
        return {'valid': False, 'error': 'Code must be a string'}, None
    points = np.load(fit_path, allow_pickle=False)['points'].tolist()
    result = await asyncio.to_thread(execute, {'mode': mode, 'code': code, 'fit_points': points})
    candidate = None
    if mode == 'fit':
        candidate = {'code': clean_code(code) if result.get('valid') else code,
                     'valid': bool(result.get('valid')), 'mse': result.get('fit', {}).get('mse'),
                     'params': result.get('params')}
    return result, candidate
