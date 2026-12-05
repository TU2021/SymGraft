import numpy as np
from s1sr.executor import execute
from s1sr.metrics import reward_from_mape, select_candidate

def score_episode(candidates, task):
    candidate=select_candidate(candidates)
    if candidate is None: return {'score':0.0,'valid':False,'reason':'no_valid_evaluated_candidate'}
    fit=np.load(task['fit_path'],allow_pickle=False)['points'].tolist()
    reward=np.load(task['reward_path'],allow_pickle=False)['points'].tolist()
    result=execute({'mode':'fit','code':candidate['code'],'fit_points':fit,'reward_points':reward})
    mape=result.get('reward_eval',{}).get('mape')
    return {'score':reward_from_mape(mape) if result.get('valid') else 0.0,'valid':bool(result.get('valid')),'selected_code':candidate['code'],'selected_params':result.get('params'),'metrics':result.get('reward_eval',{}),'error':result.get('error')}
