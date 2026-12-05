import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
from pathlib import Path
import sys,os,json,time,asyncio,threading,traceback,hashlib,resource,contextvars,math
RUN=Path(__file__).resolve().parent.parent;ROOT=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
sys.path[:0]=[str(RUN/'source'),str(RUN/'source-snapshot')]
import run_llmsrbench_outer_search as driver
import s1sr.executor as executor
from openai import AsyncOpenAI
from transformers import AutoTokenizer
import repair_json
def lossless_save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(repair_json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
driver.save=lossless_save
driver.read=lambda p:repair_json.loads(Path(p).read_text())
import s1sr.aligned_inference as aligned
aligned.dump=lossless_save
LOCK=threading.Lock(); FIT_SLOTS=threading.Semaphore(8); task_context=contextvars.ContextVar('task_id',default=None); serial=0
class TransportFault(BaseException): pass
def append(name,d):
 with LOCK:
  with (RUN/name).open('a') as f:f.write(repair_json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
native_execute=executor.execute
def execute(payload,*args,**kwargs):
 with FIT_SLOTS:
  started=time.time();result=native_execute(payload,*args,**kwargs)
 append('fit-events.jsonl',dict(task_id=task_context.get(),started_epoch=started,finished_epoch=time.time(),mode=payload.get('mode'),code=payload.get('code'),result=result,terminal_refit=bool(payload.get('reward_points'))))
 return result
executor.execute=execute;driver.RUN=RUN;driver.GROUPS=[('base_no_bank',False)]
class Tokenizer:
 def __init__(self,x):self.x=x
 def apply_chat_template(self,*a,**kw):kw['enable_thinking']=False;return self.x.apply_chat_template(*a,**kw)
 def __getattr__(self,k):return getattr(self.x,k)
def status(phase,**kw):driver.save(RUN/'controller-status.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw))
def check_hashes(expected,root=RUN):
 for name,sha in expected.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
async def main():
 global serial
 assert not (RUN/'request-ledger.jsonl').exists(),'No sampled-task automatic restart'
 tasks={d:driver.read(RUN/'tasks'/f'{d}.json') for d in ['synth','transform']};ids={t['task_id'] for ts in tasks.values() for t in ts}
 assert len(tasks['synth'])==0 and len(tasks['transform'])==20 and len(ids)==20
 check_hashes(driver.read(RUN/'execution-source-hashes.json'));check_hashes(driver.read(RUN/'scientific-source-hashes.json'));check_hashes(driver.read(RUN/'pilot-carry-hashes.json'))
 gate=driver.read(RUN/'pilot-gate-verified.json'); carried=set(gate['task_ids']);assert len(carried)==0
 schemas=driver.read(RUN/'tools.json');tokenizer=Tokenizer(AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B',local_files_only=True))
 clients=[AsyncOpenAI(base_url=f'http://127.0.0.1:{32203+i}/v1',api_key='EMPTY',max_retries=0) for i in range(2)]
 leases=asyncio.Queue()
 for repeat in range(8):
  for i in range(2):leases.put_nowait(i)
 class Router:
  pass
 client=Router();client.base_url='http://127.0.0.1:32203/v1';client.chat=Router();client.chat.completions=Router()
 async def create(**payload):
  global serial
  i=await leases.get()
  with LOCK:serial+=1;cid=serial
  append('request-ledger.jsonl',dict(call_id=cid,phase='RESERVED',epoch=time.time(),task_id=task_context.get(),port=32203+i,payload=payload,charged=True))
  try:
   result=await clients[i].chat.completions.create(**payload)
   append('request-ledger.jsonl',dict(call_id=cid,phase='RETURNED',epoch=time.time(),task_id=task_context.get(),response=result.model_dump(),charged=True));return result
  except Exception as exc:
   append('request-ledger.jsonl',dict(call_id=cid,phase='UNCERTAIN',epoch=time.time(),task_id=task_context.get(),error=repr(exc),traceback=traceback.format_exc(),charged=True));raise TransportFault(str(exc)) from exc
  finally:leases.put_nowait(i)
 client.chat.completions.create=create
 active=set();errors={};done=set(carried);slots=asyncio.Semaphore(20)
 def report(phase='RUNNING'):status(phase,active=sorted(active),completed=sorted(done),needs_action=errors,concurrency=20,fit_workers=8,engine_leases=8,pending=20-len(active)-len(done)-len(errors),pilot_carry=sorted(carried))
 async def one(dataset,task):
  async with slots:
   tid=task['task_id'];token=task_context.set(tid);active.add(tid);append('task-admissions.jsonl',dict(task_id=tid,epoch=time.time(),active_count=len(active),pid=os.getpid()));report()
   try:await driver.evaluate(dataset,[task],schemas,None,client,tokenizer,40);done.add(tid)
   except BaseException as exc:
    if isinstance(exc,(KeyboardInterrupt,SystemExit,asyncio.CancelledError)):raise
    errors[tid]=dict(error=repr(exc),traceback=traceback.format_exc(),epoch=time.time(),no_automatic_resampling=True)
    driver.save(RUN/'needs-action'/f'{tid}.json',errors[tid])
   finally:active.discard(tid);task_context.reset(token);report()
 try:
  report();await asyncio.gather(*(one(d,t) for d,ts in tasks.items() for t in ts if t['task_id'] not in carried))
  for d,ts in tasks.items():
   for horizon in [1,5,10,20,40]:driver.summarize(d,ts,horizon)
  check_hashes(driver.read(RUN/'execution-source-hashes.json'));check_hashes(driver.read(RUN/'scientific-source-hashes.json'));check_hashes(driver.read(RUN/'pilot-carry-hashes.json'))
  if errors:report('NEEDS_ACTION');return
  assert done==ids
  terminal_hashes={};rows={};normal=early=0;episode_count=0
  for d,ts in tasks.items():
   rows[d]=[]
   for t in ts:
    home=RUN/d/'base_no_bank'/t['task_id'];state=driver.read(home/'state.json');assert state['round']==40 or state['stopped'];n=state['round'];summary=home/f'round-{n:02d}'/'summary.json';result=driver.read(summary)
    normal+=int(n==40);early+=int(n<40)
    rows[d].append(dict(task_id=t['task_id'],actual_rounds=n,stopped=state['stopped'],terminal=result['terminal'],totals=result['totals']))
    terminal_hashes[str(summary.relative_to(RUN))]=hashlib.sha256(summary.read_bytes()).hexdigest()
    for p in home.glob('round-*/task-*.json'):
     record=driver.read(p);assert len(record['turns'])<=25;assert record.get('trajectory_token_budget')==16384;episode_count+=1
  driver.save(RUN/'frozen-terminal-hashes.json',terminal_hashes)
  driver.save(RUN/'results-verified.json',dict(phase='PASS',exact_task_ids=sorted(ids),synth=0,transform=20,normal40=normal,official_early_stop=early,unfinished=0,episode_count=episode_count,per_episode_responses_le25=True,trajectory16384=True,pilot_carry_count=0,source_hashes_unchanged=True))
  driver.save(RUN/'analysis.json',dict(datasets=rows,score_refits_for_audit=0,full_cost_audit_required=True,old_pilot_and_failed_startup_costs_separate=True))
  driver.save(RUN/'completion-audit.json',dict(phase='PASS_SCIENTIFIC_COST_AUDIT_PENDING',terminal_hash_count=len(terminal_hashes),pilot_hashes_unchanged=True,failed_uncertain_consumption_retained=True,shared_GPU_not_per_method_billing=True))
  report('COMPLETE')
 finally:
  for c in clients:await c.close()
if __name__=='__main__':
 started=time.time()
 try:asyncio.run(main())
 except BaseException as exc:status('NEEDS_ACTION',error=repr(exc),traceback=traceback.format_exc());raise
 finally:
  u=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN);driver.save(RUN/'controller-cost.json',dict(wall_seconds=time.time()-started,process_cpu_seconds=u.ru_utime+u.ru_stime,children_cpu_seconds=c.ru_utime+c.ru_stime,includes_model_serving=False,pilot_costs_separate=True))
