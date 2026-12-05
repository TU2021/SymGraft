import json
import numpy as np

def heldout_metrics(record,task):
 """Evaluate the already fitted parameters on hidden ID/OOD; no hidden-point refit."""
 from s1sr.executor import execute
 terminal=record['terminal']
 if not terminal.get('valid'):return dict(valid=False,reason='No valid final candidate')
 arrays=[np.load(task['ground_truth']['reward_path'])['points']]
 if task.get('ood_path'):arrays.append(np.load(task['ood_path'])['points'])
 lengths=[len(a) for a in arrays]
 code='''import json, numpy as np
from s1sr.formula import compile_formula
code = CODE_LITERAL
params = np.asarray(PARAMS_LITERAL,dtype=float)
lengths = LENGTHS_LITERAL
points=np.asarray(data_list,dtype=float)
fn=compile_formula(code,points.shape[1]-1)
output={}; start=0
for name,n in zip(['id','ood'],lengths):
 a=points[start:start+n];start+=n;y=a[:,0]
 pred=np.asarray(fn(*a[:,1:].T,params),dtype=float)
 if pred.ndim==0:pred=np.full(len(y),float(pred))
 if pred.shape!=y.shape or not np.isfinite(pred).all():
  output[name]={'valid':False};continue
 mse=float(np.mean((pred-y)**2));var=float(np.var(y))
 nmse=mse/var if var>0 else (0.0 if mse==0 else None)
 mape=float(np.mean(np.abs(y-pred)/np.maximum(np.abs(y),np.finfo(np.float64).eps)))
 def finite(v):return float(v) if v is not None and np.isfinite(v) else None
 output[name]={'valid':True,'mse':finite(mse),'nmse':finite(nmse),'r2':finite(1-nmse) if nmse is not None else None,'mape':finite(mape),'num_valid_points':len(y)}
print('BENCHMARK_METRICS_JSON='+json.dumps(output,allow_nan=False))
'''.replace('CODE_LITERAL',repr(terminal['selected_code'])).replace('PARAMS_LITERAL',repr(terminal['selected_params'])).replace('LENGTHS_LITERAL',repr(lengths))
 result=execute(dict(mode='analyze',code=code,fit_points=np.concatenate(arrays).tolist()))
 if not result.get('valid'):return dict(valid=False,error=result)
 for line in result.get('output','').splitlines():
  if line.startswith('BENCHMARK_METRICS_JSON='):return dict(valid=True,**json.loads(line.split('=',1)[1]))
 return dict(valid=False,error='Missing metrics marker',result=result)
