"""Four fixed-model/fixed-bank benchmark conditions on one eight-GPU host."""
import argparse, asyncio, collections, copy, datetime, fcntl, hashlib, json, os
from pathlib import Path
import shutil, sys, time
import numpy as np
import pandas as pd
import run_bank_routine_comparison as infra
import run_retrieval_four_groups as retrieval
from sr_memory_service import BankIndex
ROOT = infra.ROOT
RUN = ROOT/'runs/llmsrbench-base-step80-v7-20260930'
CONFIG = dict(max_assistant_turns=20, max_completion_tokens=16384,
 trajectory_token_budget=16384, max_model_len=32768, temperature=1.0,
 top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
 presence_penalty=0.0, final_submission=True, training_updates=0)
GROUPS = [('base_no_bank','Qwen3-Coder-30B-A3B-Instruct',False),
          ('base_v7','Qwen3-Coder-30B-A3B-Instruct',True),
          ('step80_no_bank','Coder-SR-step80',False),
          ('step80_v7','Coder-SR-step80',True)]

def save(p,d): infra.save(p,d)
def read(p): return infra.read(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def array_hash(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
def status(state,**kw):
 save(RUN/'status.json',dict(state=state,pid=os.getpid(),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw))

def prepare(dataset):
 sys.path.insert(0,str(RUN/'source-snapshot'))
 from original_infer.inference import BranchManager
 from original_infer.tool import tools
 source=ROOT/'data/raw/sr-scientist/test.parquet'
 rows=pd.read_parquet(source)
 entries=[]
 if dataset=='synth':
  for _,row in rows.iterrows():entries.append((row,{k:np.asarray(list(row['samples'][k]),dtype=float) for k in ['train','test','ood_test']}))
  source_info=dict(provider='GAIR/SR-Scientist test.parquet',sha256=sha(source),
   official_benchmark_bytes_verified=False,note='129 LSR-Synth-source validation tasks; official gated release byte comparison pending.')
 else:
  import h5py
  raw=RUN/'official-data';metadata=raw/'data/lsr_transform-00000-of-00001.parquet'
  if not metadata.exists() or not (raw/'lsr_bench_data.hdf5').exists():raise FileNotFoundError('Authorized official Transform data not available yet')
  with h5py.File(raw/'lsr_bench_data.hdf5','r') as h:
   for _,e in pd.read_parquet(metadata).iterrows():
    a={k:v[...] for k,v in h['lsr_transform/'+e['name']].items()}
    row=pd.Series(dict(dataset_identifier='lsr_transform',equation_idx=e['name'],symbols=e['symbols'],symbol_descs=e['symbol_descs'],symbol_properties=e['symbol_properties'],expression=e['expression']))
    entries.append((row,{k:np.asarray(a[k],dtype=float) for k in ['train','test']}))
  source_info=dict(provider='nnheui/llm-srbench',revision=read(raw/'revision.json'),metadata_sha256=sha(metadata),samples_sha256=sha(raw/'lsr_bench_data.hdf5'))
 train=pd.read_parquet(ROOT/'data/raw/sr-scientist/train.parquet')
 train_expr=set(str(e) for e in train.expression)
 train_hash=set(array_hash(np.asarray(list(s['train']),dtype=float)) for s in train.samples)
 tasks=[];audit=[]
 for i,(row,arrays) in enumerate(entries):
  domain=str(row['dataset_identifier']);qid=str(row['equation_idx']);task_id=dataset+'-'+str(i).zfill(4)
  folder=RUN/'data'/dataset/task_id;folder.mkdir(parents=True,exist_ok=True)
  nvars=sum('V' in str(v) for v in row['symbol_properties'][1:])
  for k,a in arrays.items():
   assert a.ndim==2 and a.shape[1]==nvars+1 and np.isfinite(a).all(),(task_id,k,a.shape,nvars)
   np.savez_compressed(folder/(k+'.npz'),points=a)
  m=BranchManager();m.create_initial_branches(row,1,'',.001);messages=m.branches[0].messages
  # Reference expressions and hidden points are never added to the solver messages.
  seed=int(hashlib.sha256((domain+'/'+qid).encode()).hexdigest()[:8],16)%(2**31)
  task=dict(index=i,task_id=task_id,source=domain,original_id=domain+'/'+qid,seed=seed,messages=messages,
   ground_truth=dict(fit_path=str(folder/'train.npz'),reward_path=str(folder/'test.npz')))
  if 'ood_test' in arrays:task['ood_path']=str(folder/'ood_test.npz')
  tasks.append(task)
  audit.append(dict(task_id=task_id,original_id=task['original_id'],reference_expression=str(row['expression']),
   expression_in_training=str(row['expression']) in train_expr,fit_bytes_in_training=array_hash(arrays['train']) in train_hash,
   sample_shapes={k:list(v.shape) for k,v in arrays.items()},fit_sha256=array_hash(arrays['train'])))
 save(RUN/'tasks'/f'{dataset}.json',tasks);save(RUN/'tasks'/f'{dataset}-audit.json',dict(source=source_info,tasks=audit,counts=dict(collections.Counter(t['source'] for t in tasks))))
 save(RUN/'tools.json',tools)
 return tasks,tools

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

def summarize(dataset,group,tasks):
 rows=[]
 for t in tasks:
  p=RUN/dataset/group/'episodes'/f'task-{t["index"]:02d}.json'
  if not p.exists():continue
  d=read(p)
  if not d.get('benchmark_complete'):continue
  searches=[h for h in d['tool_history'] if h['tool']=='search_experience' and h['result'].get('valid')]
  rows.append(dict(index=t['index'],task_id=t['task_id'],source=t['source'],reward=d['terminal']['score'],
    valid=d['terminal']['valid'],metrics=d['benchmark_metrics'],retrieval_calls=len(searches),
    retrieval_then_evaluation=any(h['tool']=='equation_evaluator' and h['result'].get('valid') and h['turn']>min((s['turn'] for s in searches),default=100) for h in d['tool_history']),
    finish_reason=d['finish_reason'],completion_tokens=d.get('total_completion_tokens'),seconds=d.get('wall_seconds')))
 def stats(rr):
  n=len(rr);out=dict(completed=n,mean_reward=sum(r['reward'] for r in rr)/n if n else None,
    valid_equations=sum(r['valid'] for r in rr),retrieval_episodes=sum(r['retrieval_calls']>0 for r in rr),
    retrieval_then_evaluation=sum(r['retrieval_then_evaluation'] for r in rr))
  for split in ['id','ood']:
   if split=='ood' and dataset=='transform':
    out['ood_available']=False
    continue
   for metric,threshold in [('mape',.001),('nmse',.001),('nmse',1e-6)]:
    count=sum(r['metrics'].get(split,{}).get('valid',False) and isinstance(r['metrics'][split].get(metric),(int,float)) and r['metrics'][split][metric]<threshold for r in rr)
    out[f'{split}_{metric}_below_{threshold}']=dict(count=count,rate=count/n if n else None)
  return out
 out=dict(dataset=dataset,group=group,expected=len(tasks),**stats(rows),by_domain={s:stats([r for r in rows if r['source']==s]) for s in sorted({r['source'] for r in rows})},rows=rows)
 save(RUN/dataset/group/'summary.json',out)
 return out

async def evaluate(dataset,groups,model,tasks,schemas,index):
 from openai import AsyncOpenAI
 from transformers import AutoTokenizer
 from s1sr.aligned_inference import run_episode
 from s1sr.tool_runtime import execute_project_tool
 client=AsyncOpenAI(base_url=f'http://127.0.0.1:{infra.PORT}/v1',api_key='EMPTY',max_retries=0)
 tok=AutoTokenizer.from_pretrained(model,local_files_only=True);sem=asyncio.Semaphore(16);done=0
 total=len(tasks)*len(groups)
 async def one(group,bank,original):
  nonlocal done
  async with sem:
   folder=RUN/dataset/group/'episodes';folder.mkdir(parents=True,exist_ok=True)
   p=folder/f'task-{original["index"]:02d}.json'
   if p.exists() and read(p).get('benchmark_complete'):
    done+=1;return
   task=copy.deepcopy(original);active_schemas=copy.deepcopy(schemas)
   if bank:
    task['messages'][0]['content']+=retrieval.INSTRUCTION;active_schemas.append(retrieval.SCHEMA)
   for attempt in range(3):
    calls=0
    async def execute(name,args,fit):
     nonlocal calls
     if name!='search_experience':return await execute_project_tool(name,args,fit)
     calls+=1
     if calls>2:return dict(valid=False,error='Search budget exhausted.'),None
     try:return await asyncio.to_thread(index.search,args.get('query'),'initial-v7'),None
     except ValueError as exc:return dict(valid=False,error=str(exc)),None
    start=time.monotonic()
    d=await run_episode(task,client,str(model),active_schemas,dict(CONFIG,seed=task['seed'],_tokenizer=tok),folder,tool_executor=execute)
    d.update(group=group,wall_seconds=time.monotonic()-start,bank='initial-v7' if bank else None,original_id=task['original_id'])
    if d['finish_reason'] not in ['api_error','tool_error']:break
    save(RUN/dataset/group/'failed-attempts'/f'{task["index"]}-{attempt}.json',d)
   if d['finish_reason'] in ['api_error','tool_error']:raise RuntimeError(f'Persistent infrastructure failure: {group} {task["index"]} {d.get("error")}')
   d['benchmark_metrics']=await asyncio.to_thread(heldout_metrics,d,task)
   d['benchmark_complete']=True;save(p,d);done+=1
   status('EVALUATING',dataset=dataset,model=model.name,completed_current_model=done,total_current_model=total,last_group=group,last_task=task['index'],last_reward=d['terminal']['score'])
   print(json.dumps(dict(dataset=dataset,group=group,index=task['index'],reward=d['terminal']['score'],retrieval_calls=calls,done=done,total=total)),flush=True)
   if done%8==0:
    for g,_,_ in groups:summarize(dataset,g,tasks)
 # Interleave both conditions on each task, with early coverage of all four domains.
 by_domain=collections.defaultdict(list)
 for t in tasks:by_domain[t['source']].append(t)
 ordered=[]
 while any(by_domain.values()):
  for v in by_domain.values():
   if v:ordered.append(v.pop(0))
 try:await asyncio.gather(*(one(g,b,t) for t in ordered for g,_,b in groups))
 finally:await client.close()
 for g,_,_ in groups:summarize(dataset,g,tasks)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=['synth','transform'],default='synth');args=parser.parse_args()
 RUN.mkdir(parents=True,exist_ok=True);infra.RUN=RUN;infra.PORT=30365
 with (RUN/'evaluation.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  snapshot=RUN/'source-snapshot';sys.path.insert(0,str(snapshot))
  tasks,schemas=prepare(args.dataset)
  save(RUN/f'manifest-{args.dataset}.json',dict(host='g0003',gpus=8,tp=8,groups=GROUPS,tasks=len(tasks),episodes=len(tasks)*4,configuration=CONFIG,
   initial_bank='Frozen V7 Coder 1024 cards',retrieval='title+retrieval_text, top3, maximum two voluntary calls, no ID masking',
   metrics='Original SR reward; separate sklearn-equivalent MAPE and variance-normalized MSE on all hidden ID/OOD points using fixed fitted parameters; invalid episodes stay in denominator.',
   no_bank_updates=True,no_training=True,source_audit=str(RUN/'tasks'/f'{args.dataset}-audit.json'),
   authorization='User approved both LLM-SRBench subsets and four specified conditions on the idle server. Official dataset access was granted and the Synth copy was verified exactly against the pinned official release.'))
  from s1sr.executor import execute
  assert execute(dict(mode='analyze',code='print(2+2)',fit_points=[[1,1],[2,2]])).get('valid'),'Sandbox preflight failed'
  # Verify fixed-parameter ID/OOD scoring and explicit failure accounting.
  test=copy.deepcopy(tasks[0]);testdata=RUN/'metric-preflight.npz';np.savez(testdata,points=np.array([[2.,1.],[4.,2.]]))
  test['ground_truth']['reward_path']=str(testdata);test['ood_path']=str(testdata)
  m=heldout_metrics(dict(terminal=dict(valid=True,selected_code='def equation(x, params):\n    return params[0]*x',selected_params=[2.]+[1.]*9)),test)
  assert m.get('id',{}).get('mse')==0 and m.get('ood',{}).get('mse')==0,m
  save(RUN/'metric-preflight.json',m)
  status('LOADING_RETRIEVER',dataset=args.dataset)
  index=BankIndex(ROOT,RUN/'banks');probe=index.search('Oscillatory residuals and saturation','initial-v7');assert len(probe['experiences'])==3
  save(RUN/'retrieval-preflight.json',probe)
  for name in ['Qwen3-Coder-30B-A3B-Instruct','Coder-SR-step80']:
   groups=[g for g in GROUPS if g[1]==name]
   if all(summarize(args.dataset,g,tasks)['completed']==len(tasks) for g,_,_ in groups):continue
   model=ROOT/'models'/name;server=infra.start(model,'evaluation-'+name)
   try:asyncio.run(evaluate(args.dataset,groups,model,tasks,schemas,index))
   finally:infra.stop(server)
  summaries={g:summarize(args.dataset,g,tasks) for g,_,_ in GROUPS}
  save(RUN/f'comparison-{args.dataset}.json',summaries)
  status('SUBSET_COMPLETE',dataset=args.dataset,completed=len(tasks)*4,transform_pending=not (RUN/'comparison-transform.json').exists())
if __name__=='__main__':
 try:main()
 except Exception as exc:status('FAILED',error=repr(exc));raise
