"""Offline common scoring of a frozen native final candidate; never refit."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
import argparse,json,re,sys
from pathlib import Path
import numpy as np
ORIGINAL_NDARRAY_TYPE = np.ndarray
from sympy import Symbol,sympify,lambdify,exp,pi,E
from sympy.parsing.sympy_parser import parse_expr,standard_transformations,implicit_multiplication_application

def prediction(final,points):
 names=final['input_names'];x=points[:,1:]
 if final.get('code'):
  scope={'np':np,'numpy':np}
  try:
   exec(final['code'],scope)
   out=scope['equation'](*x.T,np.array(final['params'],dtype=float))
  finally:
   np.ndarray=ORIGINAL_NDARRAY_TYPE
 else:
  expr=final['expression'].strip();expr=expr.split('=',1)[1] if '=' in expr else expr
  expr=expr.translate(str.maketrans({'−':'-','–':'-','×':'*','÷':'/'})).replace('np.','').replace('numpy.','').replace('^','**')
  symbols={'e':E,'pi':pi,'pow2':lambda v:v**2,'pow3':lambda v:v**3,'sigmoid':lambda v:1/(1+exp(-v))};symbols.update({n:Symbol(n) for n in names});symbols.update({n:Symbol(n) for n in final.get('parameter_map',{})})
  parsed=parse_expr(expr,local_dict=symbols,transformations=standard_transformations+(implicit_multiplication_application,))
  parsed=parsed.subs({Symbol(k):float(v) for k,v in final.get('parameter_map',{}).items()})
  unknown=parsed.free_symbols-set(symbols[n] for n in names)
  if unknown:raise ValueError('Unresolved native parameters: '+str(unknown))
  out=lambdify([symbols[n] for n in names],parsed,modules='numpy')(*x.T)
 return np.broadcast_to(np.asarray(out,dtype=float),(len(points),)).copy()

def main():
 p=argparse.ArgumentParser();p.add_argument('--final',type=Path,required=True);p.add_argument('--private-task',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 root=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)));sys.path.insert(0,str(root/'code/src'))
 from common_metrics import metrics,reward_from_mape
 final=json.loads(a.final.read_text());task=json.loads(a.private_task.read_text());truth=task['ground_truth'];result=dict(method=final['method'],task_id=final['task_id'],parameters_refitted=False,final_selected_before_hidden_scoring=True,valid=False,reward=0.,metrics={f'acc_{x}':0. for x in ['0.1','0.01','0.001']})
 try:
  f=np.load(truth['fit_path'])['points'];h=np.load(truth['reward_path'])['points'];pf=prediction(final,f);ph=prediction(final,h)
  fm=metrics(f[:,0],pf);hm=metrics(h[:,0],ph);result.update(valid=True,reward=reward_from_mape(hm['mape']),metrics=hm,visible_metrics=fm)
  zero=np.isclose(h[:,0],0);rel=np.zeros(len(h));rel[~zero]=np.abs((ph[~zero]-h[~zero,0])/h[~zero,0]);rel[zero]=np.where(np.abs(ph[zero] - h[zero, 0]) <= 1e-9,0,np.inf)
  result['acc_all']={str(t):float(np.all(rel<t)) for t in [.1,.01,.001]}
  predictions=dict(fit_prediction=pf,hidden_prediction=ph)
  if task.get('ood_path'):
   try:
    ood=np.load(task['ood_path'])['points'];po=prediction(final,ood);om=metrics(ood[:,0],po);result['ood']=dict(valid=True,reward=reward_from_mape(om['mape']),metrics=om);predictions['ood_prediction']=po
   except Exception as error:result['ood']=dict(valid=False,error=repr(error))
  np.savez_compressed(a.out.parent/'final-predictions.npz',**predictions)
 except Exception as e:result['error']=type(e).__name__+': '+str(e)
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result))
if __name__=='__main__':main()
