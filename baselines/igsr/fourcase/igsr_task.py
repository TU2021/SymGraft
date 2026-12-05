"""Invoke five released search methods on public observations, without references.

Profiles separate development checks from full, native-budget benchmark runs.
The hidden observations are unavailable to this process.
"""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
import argparse,importlib,json,os,re,sys,time,resource,hashlib
from functools import partial
from pathlib import Path
import numpy as np
class TransportFault(BaseException):pass
MODEL=('@SYMGRAFT_RUNTIME_ROOT@/models/Qwen3.5-9B'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT))

def main():
 p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--task',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--profile',choices=['compat-pilot','full'],default='compat-pilot');p.add_argument('--relay-port',type=int,default=34884);a=p.parse_args();full=a.profile=='full'
 t=json.loads(a.task.read_text());search_seed=t.get('search_seed',t['seed']);import random;random.seed(search_seed);np.random.seed(search_seed);assert not any(k in t for k in ['ground_truth','reward_path','reference','expression'])
 out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);os.chdir(out)
 import fcntl
 tasklock=(out/'task.lock').open('a');fcntl.flock(tasklock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (out/'response-budget.sqlite3').exists():
  proof=out/'first-boundary-offline-proof.json'
  if not proof.exists() or json.loads(proof.read_text())['phase']!='PASS':raise RuntimeError('Existing budget/state requires verified replay; do not silently resample')
  import sqlite3
  with sqlite3.connect(out/'response-budget.sqlite3') as db:
   prior=dict(db.execute('SELECT state,count(*) FROM calls GROUP BY state'));assert prior=={'UNCERTAIN':1},prior
  assert not (out/'candidate-events.jsonl').exists(),'Only zero-return first-boundary continuation allowed'

 (out/'native-adapter-source.py').write_bytes(Path(__file__).read_bytes())
 (out/'source-hash.json').write_text(json.dumps(dict(native_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
 os.environ['SR_BASELINE_COST_DIR']=str(out)
 os.environ['PYTHONPATH']=str(a.root/'adapters/cost-hooks')+os.pathsep+str(a.root/'adapters')+os.pathsep+os.environ.get('PYTHONPATH','')
 import native_cost_context
 native_cost_context.activate()
 (out/'cost-context.json').write_text(json.dumps(dict(task_id=t['task_id'],method=a.method,start_epoch=time.time(),pid=os.getpid(),paid_api=False,reference_provided=False),indent=2))
 data=np.load(t['fit_path'])['points'];names=t['input_names'];x=data[:,1:];y=data[:,0]
 assert len(names)==x.shape[1]
 rng=np.random.default_rng(t['seed']);idx=rng.permutation(len(y));cut=max(1,min(len(y)-1,int(len(y)*0.8)));tr,va=idx[:cut],idx[cut:]
 (out/'split.json').write_text(json.dumps(dict(training_indices=tr.tolist(),validation_indices=va.tolist(),hidden_access=False)))
 m=a.method;assert m=='IGSR';repo=Path(__file__).resolve().parents[1]/'repo';sys.path.insert(0,str(repo/'src'));sys.path.insert(0,str(repo));url=f"http://localhost:{a.relay_port}/{m}/{t['task_id']}/v1"
 comp=dict(mode='openai',model=MODEL,base_url=url,api_key='local-relay',max_tokens=4096,temperature=0.7)
 (out/'public-task.json').write_text(json.dumps(t,indent=2));native={};final={}
 if m=='IGSR':
  import pandas as pd
  from omegaconf import OmegaConf
  from igsr.dataset import DataBundle
  from igsr.agent.agent import LiteLLMAgent
  mod=importlib.import_module('igsr.method.igsr')
  def df(ii):return pd.DataFrame(np.column_stack([x[ii],y[ii]]),columns=names+['y'])
  # The upstream return ranks dataset_test. Use only visible validation here.
  bundle=DataBundle(name=t['task_id'],data_settings=None,dataset_train=df(tr),dataset_validation=df(va),dataset_test=df(va),target_columns=['y'],equation=None,data_dictionary=t['background'])
  mod.get_dataset=lambda cfg:bundle
  # Export full-precision OLS coefficients while returning the exact upstream
  # display string to its prompts. Rounded display equations are not scored.
  pretty=mod.pretty_equations;exports=[]
  def exported_pretty(*pos,**kw):
   display=pretty(*pos,**kw);w=np.asarray(kw['w']).reshape(-1);terms=kw['terms'];intercept=np.asarray(kw.get('intercept') if kw.get('intercept') is not None else 0.).reshape(-1)[0]
   expression=repr(float(intercept))+' + '+' + '.join('('+repr(float(c))+')*('+term+')' for c,term in zip(w,terms))
   from igsr.method.igsr_utils import safe_eval
   visible={n:x[va,i] for i,n in enumerate(names)};pred=np.full(len(va),float(intercept))
   for c,term in zip(w,terms):pred+=float(c)*safe_eval(term,visible)
   exports.append(dict(display=display,expression=expression,visible_mse=float(np.mean((pred-y[va])**2))));return display
  mod.pretty_equations=exported_pretty
  init=LiteLLMAgent.__init__
  def routed(self,*pos,**kw):
   kw['task_description'] = kw.get('task_description','') + '\nAvailable input variable names: ' + ', '.join(names) + '. Use these exact names, not the generic names in the example.\n'
   kw['completion_kwargs']=dict(kw.get('completion_kwargs') or {},api_base=url);init(self,*pos,**kw)
  LiteLLMAgent.__init__=routed
  from igsr_compat import install
  repairs=install(LiteLLMAgent,mod,names)
  from response_budget import ResponseBudget
  import litellm
  budget=ResponseBudget(out,limit=1000);mod.BUDGET=budget
  charged_completion=budget.wrap_completion(litellm.completion)
  def isolated_transport_completion(*pos,**kw):
   try:return charged_completion(*pos,**kw)
   except Exception as exc:raise TransportFault(str(exc)) from exc
  litellm.completion=isolated_transport_completion
  propose=mod.propose_and_prune_once
  def observed_propose(*pos,**kw):
   state=propose(*pos,**kw);budget.observe(state,exports);return state
  mod.propose_and_prune_once=observed_propose
  repairs.update(response_budget='1000taskglobal; format/seed retries share; SDK implicit retries0; graceful exhaustion',token_stop=False,search_native=True)
  (out/'compatibility.json').write_text(json.dumps(repairs,indent=2))
  base=repo/'experiments/igsr/conf';exp=OmegaConf.merge(OmegaConf.load(base/'experiment/experiment_base.yaml'),OmegaConf.load(base/'experiment/igsr.yaml'));exp.pop('defaults',None)
  if not full:exp.update(dict(total_budget=3,n_iters=3,n_successors=1,depth_limit=3,max_agent_steps=5,retry_attempts=10,first_round_n_candidates=4,terms_per_round=3,preview_N_elements=15,keep_n_terms=4,early_stop_enabled=False))
  if not full:exp['allow_error_history_length']=999999
  else:exp.update(dict(n_seeds=1,algorithmic_pruning=True,keep_n_terms=6,total_budget=99999,early_stop_enabled=False,break_on_tokens=False,break_above_N_tokens=300000,allow_error_history_length=99999,fallback_ridge_small_alpha_for_stability=True))
  cfg=OmegaConf.create(dict(logging=dict(logger_name='pilot.'+t['task_id'],mode='w',log_file=str(out/'native.jsonl')),experiment=exp,llm=dict(kind='openai',deployment=MODEL,api_key='local-relay',endpoint=url),dataset=dict(kind='synthetic',name=t['task_id'],task='regression',target_columns=['y'],multiple_output_targets=False,seed=t['seed'])))
  OmegaConf.save(cfg,out/'config.yaml')
  attempts=int(exp.max_retry_seed) if full else 1
  for attempt in range(1,attempts+1):
   try:
    native=mod.igsr(cfg,seed=search_seed);budget.finalize();break
   except Exception as error:
    with (out/'seed-retries.jsonl').open('a') as f:f.write(json.dumps(dict(attempt=attempt,error=repr(error),epoch=time.time()))+'\n')
    if attempt==attempts:raise
  matches=[r for r in exports if r['display']==native.get('best_formula')];assert matches,'Missing full-precision native OLS export';final=dict(expression=min(matches,key=lambda r:abs(r['visible_mse']-native['best_metric']))['expression'],display_expression=native.get('best_formula'),parameter_map={},selection='native visible-validation ranking',optimizer='native OLS; full-precision coefficients exported');final['code']='def equation('+', '.join(names+['params'])+'):\n    return '+final['expression'];final['params']=[]
 budget.finalize()
 (out/'native-result.json').write_text(json.dumps(native,default=str,indent=2))
 final.update(method=m,task_id=t['task_id'],source=t['source'],input_names=names,seed=search_seed,profile=a.profile,reference_provided=False,hidden_used_in_search=False)
 assert final.get('expression') or final.get('code'),'No final expression'
 (out/'final.json').write_text(json.dumps(final,default=str,indent=2));print(json.dumps(dict(method=m,task_id=t['task_id'],final_saved=True)))
if __name__=='__main__':
 start=time.time()
 try:main()
 finally:
  folder=os.environ.get('SR_BASELINE_COST_DIR')
  if folder:
   own=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
   (Path(folder)/'process-cost.json').write_text(json.dumps(dict(wall_seconds=time.time()-start,process_cpu_seconds=own.ru_utime+own.ru_stime,finished_children_cpu_seconds=children.ru_utime+children.ru_stime,process_peak_rss_kib=own.ru_maxrss,children_peak_rss_kib=children.ru_maxrss,finished_epoch=time.time()),indent=2))
