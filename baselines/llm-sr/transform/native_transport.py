"""Infrastructure-only: preserve actual native wire, fresh TCP, no read deadline."""
from pathlib import Path
import json,os,time,hashlib,uuid,threading,importlib
LOCK=threading.RLock()
def append(name,row):
 out=Path(os.environ['NATIVE_WIRE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
 with LOCK,(out/name).open('a')as f:
  f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def target(url):
 from urllib.parse import urlparse
 u=urlparse(str(url));return u.hostname in ('localhost','127.0.0.1')and u.port==int(os.environ['NATIVE_RELAY_PORT'])and u.path.endswith('/chat/completions')
def before(url,body):
 raw=body.decode()if isinstance(body,bytes)else body;payload=json.loads(raw);uid=uuid.uuid4().hex
 append('native-wire-starts.jsonl',{'request_id':uid,'epoch':time.time(),'url':str(url),'full_native_payload':payload,'actual_SDK_body':raw,'actual_SDK_body_SHA':hashlib.sha256(raw.encode()).hexdigest(),'persisted_before_transport':True})
 return uid
def done(uid,response=None,error=None):
 append('native-wire-status.jsonl',{'request_id':uid,'epoch':time.time(),'phase':'RETURNED_HTTP'if error is None else'UNCERTAIN','http_status':getattr(response,'status_code',None),'error':repr(error)if error else None,'unknown_cost_not_zero':error is not None})
def install():
 for name in ['httpx','httpx2']:
  try:m=importlib.import_module(name)
  except ImportError:continue
  for cls in [m.Client,m.AsyncClient]:
   init=cls.__init__
   def configured(self,*a,_init=init,_m=m,**kw):
    kw['limits']=_m.Limits(max_keepalive_connections=0,max_connections=100)
    return _init(self,*a,**kw)
   cls.__init__=configured
  old=m.Client.send
  def send(self,request,*a,_old=old,**kw):
   if not target(request.url):return _old(self,request,*a,**kw)
   uid=before(request.url,request.content);request.headers['Connection']='close';request.extensions['timeout']={'read':None,'connect':30,'write':30,'pool':30}
   try:r=_old(self,request,*a,**kw)
   except Exception as e:done(uid,error=e);raise
   done(uid,r);return r
  m.Client.send=send
  old=m.AsyncClient.send
  async def asend(self,request,*a,_old=old,**kw):
   if not target(request.url):return await _old(self,request,*a,**kw)
   uid=before(request.url,request.content);request.headers['Connection']='close';request.extensions['timeout']={'read':None,'connect':30,'write':30,'pool':30}
   try:r=await _old(self,request,*a,**kw)
   except Exception as e:done(uid,error=e);raise
   done(uid,r);return r
  m.AsyncClient.send=asend
 try:import requests
 except ImportError:return
 old=requests.Session.send
 def send_requests(self,request,*a,**kw):
  if not target(request.url):return old(self,request,*a,**kw)
  uid=before(request.url,request.body);request.headers['Connection']='close';kw['timeout']=(30,None)
  try:r=old(self,request,*a,**kw)
  except Exception as e:done(uid,error=e);raise
  done(uid,r);return r
 requests.Session.send=send_requests
