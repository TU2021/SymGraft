"""Thin scientific tool hook: invoke existing G-R+shape functions, never an LLM."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[2]))
from pathlib import Path
import os,sys,json,time,hashlib,fcntl,contextlib,asyncio,math,traceback
N=Path(os.environ['GR_RL_RUN']);request=json.loads(Path(sys.argv[1]).read_text());T=N/'episodes'/request['instance_id'];T.mkdir(parents=True,exist_ok=True)
def save(p,z):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(z,indent=2,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@contextlib.contextmanager
def lease(kind,count):
 while True:
  for i in range(count):
   f=(N/'locks'/f'{kind}-{i}').open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:f.close();continue
   try:yield
   finally:fcntl.flock(f,fcntl.LOCK_UN);f.close()
   return
  time.sleep(.1)
def main():
 with(T/'state.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);path=T/'scientific-state.json';op=request['operation'];manifest=json.loads((N/'resource/initial-state-manifest.json').read_text());row=manifest['tasks'][request['task_id']]
  if not path.exists():
   assert op=='create'
   for f,h in row['sha256'].items():assert sha(Path(f))==h,f
   for name in ['scientific-source-hashes.json','task-data-hashes.json']:
    pins=json.loads((N/'resource'/name).read_text())
    selected=pins if name=='scientific-source-hashes.json'else{k:h for k,h in pins.items()if k in json.loads(Path(row['state']).read_text())['task']['ground_truth'].values()}
    for f,h in selected.items():assert sha(Path(f))==h,f
   initial=json.loads(Path(row['state']).read_text());s={'task':initial['task'],'pool':initial['pool'],'bank':initial['bank'],'names':initial['names'],'proposed':False,'invalid_order':False,'scientific_actions':0,'training_only':True,'initial_state_source':row['state'],'initial_state_not_resampled':True}
   policy_path=N/'resource/duplicate-grshape-policy.json'
   if policy_path.exists():
    import re
    policy=json.loads(policy_path.read_text())
    steps=re.findall(r'training/global_step:(\d+)',Path(policy['training_log']).read_text(errors='replace'))
    completed=int(steps[-1]) if steps else 0
    if completed>=policy['effective_after_completed_step']:
     s['reward_policy']='duplicate_gr_shape_feedback_v2'
   save(path,s)
  s=json.loads(path.read_text());assert s['task']['task_id']==request['task_id'];folder=T/'round-02';folder.mkdir(exist_ok=True)
  if op=='create':return {'created':True,'initial_state_only_no_model_or_fit':True}
  if op=='finish'and(T/'final-training-reward.json').exists():return json.loads((T/'final-training-reward.json').read_text())
  if op=='finish'and(not s['proposed']or s['invalid_order']):
   result={'reward':-1.0,'reason':'No complete first G-R+shape proposal action or invalid action order','budget_unfinished':True};save(T/'final-training-reward.json',result);return result
  if op!='gr_shape'and op!='finish'and not s['proposed']:
   s['invalid_order']=True;save(path,s);return {'valid':False,'error':'Call gr_shape once before equation_evaluator/data_analyzer. This episode will retain its invalid-action reward.'}
  if op=='gr_shape' and s['proposed'] and s.get('reward_policy')=='duplicate_gr_shape_feedback_v2':
   s['duplicate_gr_shape_rejections']=s.get('duplicate_gr_shape_rejections',0)+1
   save(path,s)
   return {'valid':False,'error':'gr_shape has already completed. This repeated call was not executed. Continue with equation_evaluator/data_analyzer or finish; existing candidates remain eligible for the final reward.','executed':False,'existing_candidates_preserved':True}
  # Exact preexisting scientific functions; private Julia117 environment and global resource leases.
  os.environ.update(json.loads((N/'frozen-julia-environment.json').read_text()));os.environ.update(GR_RUN=str(T),GR_GROUP='GR-shape-training',GR_VARIANT='shape',GR_STAGE='training',ABLATION_ARM='FULL',FROZEN_JULIA_ENV_FILE=str(N/'frozen-julia-environment.json'))
  sys.path[:0]=[str(N/'adapters'),str(N/'scientific-source'),str(N/'source-snapshot')]
  import native_driver as d
  d.FIT_SEM=asyncio.Semaphore(8);original_mixed=d.baseline.mixed_execute
  def mixed(*args,**kwargs):
   with lease('fit',8):return original_mixed(*args,**kwargs)
  d.baseline.mixed_execute=mixed
  task=s['task'];outer=2
  if op=='gr_shape':
   if s['proposed']:
    s['invalid_order']=True;save(path,s);return {'valid':False,'error':'Only one feature proposal action is allowed per episode; no retry.'}
   try:features,rejected=d.parse_proposal(json.dumps(request['parameters']),s['names'],task['task_id'],outer)
   except (ValueError,KeyError,TypeError,json.JSONDecodeError)as e:features=[];rejected=[{'error':repr(e)}]
   proposal={'features':features,'rejected':rejected,'assistant_responses':1,'usage':{},'no_extra_model_call':True};save(folder/'feature-proposal.json',proposal)
   bank={f['id']:f for f in s['bank']}
   for f in features:bank.setdefault(f['id'],f)
   with lease('composition',4):search=d.compose(list(bank.values()),task['ground_truth']['fit_path'],s['names'],str(folder),(task['seed']+outer*1000003)%2**31,True,None,min(s['pool'],key=lambda c:c['mse']))
   save(folder/'composition-search.json',search);fits=asyncio.run(d.fit_compositions(search,task,folder,outer));s['pool']=d.baseline.merge_pool(s['pool'],fits['candidates']);s['bank']=search.get('profiled_bank',list(bank.values()));s['proposed']=True;s['scientific_actions']+=1;save(path,s)
   active=set(search.get('active_features',[]));return {'valid':True,'G_R_shape_completed':True,'PySR_executed':search['pysr_executed'],'candidate_equations':[{k:c.get(k)for k in ['code','params','mse','mape']}for c in sorted(s['pool'],key=lambda c:c['mse'])[:3]],'active_features':[f['expression']for f in s['bank']if f['id']in active],'instruction':'Use equation_evaluator and data_analyzer to refine the equation; candidate constants remain tunable.'}
  if op in ['equation_evaluator','data_analyzer']:
   value,candidate=asyncio.run(d.baseline.mixed_tool(op,request['parameters'],task['ground_truth']['fit_path'],folder));s['scientific_actions']+=1
   if candidate is not None:
    candidate=dict(candidate,outer_round=2,mape=value.get('fit',{}).get('mape'));s['pool']=d.baseline.merge_pool(s['pool'],[candidate])
   save(path,s);return value
  assert op=='finish'
  import numpy,scipy;sys.path.append(('@SYMGRAFT_RUNTIME_ROOT@/baselines/sr-scientist-qwen35/env-qwen35/lib/python3.12/site-packages'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)));terminal=asyncio.run(d.terminal_result(s['pool'],task,folder));nmse=terminal.get('metrics',{}).get('nmse');reward=.5-math.atan(math.log10(nmse+1e-12))/math.pi if terminal.get('valid')and isinstance(nmse,(int,float))and math.isfinite(nmse)and nmse>=0 else-1.0
  result={'reward':reward,'native_terminal':str(folder/'native-terminal-result.json'),'training_reward_nmse':nmse,'selected_by_visible_fit_only':True,'training_only_no_dev_or_test':True,'scientific_actions':s['scientific_actions'],'native_refit_terminal_once':True};save(T/'final-training-reward.json',result);return result
try:save(Path(request['result']),main())
except BaseException as e:
 save(T/('infrastructure-failure-'+str(time.time_ns())+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'no_automatic_retry':True});raise
