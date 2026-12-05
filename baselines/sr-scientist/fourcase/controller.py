from pathlib import Path
import sys,json,os,time,asyncio,threading,traceback,resource,hashlib
RUN=Path(__file__).resolve().parent.parent;ROOT=RUN.parent.parent
sys.path[:0]=[str(RUN/'source'),str(RUN/'source-snapshot')]
import run_llmsrbench_outer_search as driver
from openai import AsyncOpenAI
from transformers import AutoTokenizer
import s1sr.executor as executor
LOCK=threading.Lock();serial=0;native_execute=executor.execute
class TransportFault(BaseException):pass
def append(n,d):
 with LOCK:
  with (RUN/n).open('a')as f:f.write(json.dumps(d,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def fit(payload,*a,**kw):
 started=time.time();result=native_execute(payload,*a,**kw);append('fit-events.jsonl',{'started_epoch':started,'finished_epoch':time.time(),'mode':payload.get('mode'),'code':payload.get('code'),'result':result,'terminal_refit':bool(payload.get('reward_points'))});return result
executor.execute=fit
driver.RUN=RUN;driver.GROUPS=[('base_no_bank',False)]
class Tokenizer:
 def __init__(self,x):self.x=x
 def apply_chat_template(self,*a,**kw):kw['enable_thinking']=False;return self.x.apply_chat_template(*a,**kw)
 def __getattr__(self,k):return getattr(self.x,k)
def status(phase,**kw):driver.save(RUN/'controller-status.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw))
async def main():
 global serial
 tasks={d:driver.read(RUN/'tasks'/f'{d}.json')for d in ['synth','transform']};schemas=driver.read(RUN/'tools.json');tokenizer=Tokenizer(AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B',local_files_only=True));client=AsyncOpenAI(base_url='http://127.0.0.1:31001/v1',api_key='EMPTY',max_retries=0)
 original=client.chat.completions.create
 async def create(**kw):
  global serial
  with LOCK:serial+=1;cid=serial
  append('request-ledger.jsonl',{'call_id':cid,'phase':'RESERVED','epoch':time.time(),'payload':kw,'charged':True})
  try:
   result=await original(**kw);append('request-ledger.jsonl',{'call_id':cid,'phase':'RETURNED','epoch':time.time(),'response':result.model_dump(),'charged':True});return result
  except Exception as e:
   append('request-ledger.jsonl',{'call_id':cid,'phase':'UNCERTAIN','epoch':time.time(),'error':repr(e),'charged':True});raise TransportFault(str(e))from e
 client.chat.completions.create=create
 active=set();errors={};done=set();status('RUNNING',active=[],completed=[],concurrency=4)
 async def one(d,t):
  tid=t['task_id'];active.add(tid);status('RUNNING',active=sorted(active),completed=sorted(done),needs_action=errors,concurrency=4)
  try:
   await driver.evaluate(d,[t],schemas,None,client,tokenizer,40);done.add(tid)
  except BaseException as e:
   if isinstance(e,(KeyboardInterrupt,SystemExit,asyncio.CancelledError)):raise
   errors[tid]={'error':repr(e),'traceback':traceback.format_exc(),'no_automatic_resampling':True};driver.save(RUN/f'{tid}-needs-action.json',errors[tid])
  finally:
   active.discard(tid);status('RUNNING'if active else'FINALIZING',active=sorted(active),completed=sorted(done),needs_action=errors,concurrency=4)
 try:
  await asyncio.gather(*(one(d,t)for d,ts in tasks.items()for t in ts))
  for d,ts in tasks.items():
   for horizon in [1,5,10,20,40]:driver.summarize(d,ts,horizon)
  hashes={k:hashlib.sha256((RUN/k).read_bytes()).hexdigest()for k in driver.read(RUN/'scientific-source-hashes.json')};assert hashes==driver.read(RUN/'scientific-source-hashes.json')
  status('COMPLETE'if not errors else'NEEDS_ACTION',active=[],completed=sorted(done),needs_action=errors,concurrency=4,training_updates=0,scientific_hashes_unchanged=True)
 finally:await client.close()
if __name__=='__main__':
 try:asyncio.run(main())
 except BaseException as e:status('NEEDS_ACTION',error=repr(e),traceback=traceback.format_exc());raise
 finally:
  u=resource.getrusage(resource.RUSAGE_SELF);driver.save(RUN/'controller-cost.json',{'process_cpu_seconds':u.ru_utime+u.ru_stime,'max_rss':u.ru_maxrss,'includes_model_serving':False})
