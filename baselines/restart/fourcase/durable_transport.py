"""Durable wire observations and fail-closed transport; no native prompt/search/fitter changes."""
import json,time,os,threading,traceback,uuid,resource
from pathlib import Path
LOCK=threading.RLock();OUT=None

def append(name,x):
 with LOCK:
  with(OUT/name).open('a')as f:f.write(json.dumps(x,ensure_ascii=False,default=str)+'\n');f.flush();os.fsync(f.fileno())

def abort(error,ident,payload):
 append('transport-failure.jsonl',dict(epoch=time.time(),native_request_id=ident,error=repr(error),traceback=traceback.format_exc(),full_native_payload=payload,no_retry=True,uncertain_charged_unknown_nonzero=True))
 # Native bare-except transport retry loops cannot catch an atomic owned-process exit.
 # Close only this task's cached E2E child; shared engines/other natives remain untouched.
 try:
  import runtime_optimizations as r
  if r._E2E is not None:r._E2E.close()
 except BaseException:pass
 try:
  import native_cost_context
  own=resource.getrusage(resource.RUSAGE_SELF);child=resource.getrusage(resource.RUSAGE_CHILDREN)
  (OUT/'interrupted-process-cost.json').write_text(json.dumps(dict(epoch=time.time(),recorded_self_cpu=own.ru_utime+own.ru_stime,recorded_exited_child_cpu=child.ru_utime+child.ru_stime,unfinished_child_CPU_may_be_missing=True,unknown_cost_not_zero=True)))
 except BaseException:pass
 os._exit(75)

def install(out):
 global OUT
 OUT=Path(out)
 import openai,openai._base_client as backend
 httpx=getattr(backend,'httpx',None) or getattr(backend,'_httpx',None)
 if httpx is None:
  try:import httpx2 as httpx
  except ImportError:import httpx
 old_sync=openai.OpenAI;old_async=openai.AsyncOpenAI
 class Sync(old_sync):
  def __init__(self,*a,**kw):
   kw.update(max_retries=0,timeout=httpx.Timeout(connect=30,read=None,write=30,pool=30),http_client=httpx.Client(limits=httpx.Limits(max_keepalive_connections=0),headers={'Connection':'close'}));super().__init__(*a,**kw)
 class Async(old_async):
  def __init__(self,*a,**kw):
   kw.update(max_retries=0,timeout=httpx.Timeout(connect=30,read=None,write=30,pool=30),http_client=httpx.AsyncClient(limits=httpx.Limits(max_keepalive_connections=0),headers={'Connection':'close'}));super().__init__(*a,**kw)
 openai.OpenAI=Sync;openai.AsyncOpenAI=Async
 send=httpx.Client.send;asend=httpx.AsyncClient.send
 def before(request):
  if not request.url.path.endswith('/chat/completions'):return None,None
  raw=json.loads(request.content);ident=uuid.uuid4().hex;request.headers['X-SR-Native-Request-ID']=ident;request.headers['Connection']='close';request.extensions['timeout']={'connect':30,'read':None,'write':30,'pool':30}
  append('native-request-starts.jsonl',dict(native_request_id=ident,epoch=time.time(),url=str(request.url),full_native_payload=raw));return ident,raw
 def after(response,ident,raw):
  if not ident:return response
  response.raise_for_status();body=response.json();assert isinstance(body.get('choices'),list)
  append('native-response-returns.jsonl',dict(native_request_id=ident,epoch=time.time(),response=body,actual_model_return=True));return response
 def wrapped(self,request,*a,**kw):
  ident,raw=before(request)
  try:
   response=send(self,request,*a,**kw)
   if ident:response.read()
   return after(response,ident,raw)
  except BaseException as e:
   if ident:abort(e,ident,raw)
   raise
 async def awrapped(self,request,*a,**kw):
  ident,raw=before(request)
  try:
   response=await asend(self,request,*a,**kw)
   if ident:await response.aread()
   return after(response,ident,raw)
  except BaseException as e:
   if ident:abort(e,ident,raw)
   raise
 httpx.Client.send=wrapped;httpx.AsyncClient.send=awrapped
