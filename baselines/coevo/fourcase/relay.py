import json,sqlite3,threading,time,urllib.request,os,sys,traceback,hashlib,fcntl
from contextlib import contextmanager
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
N=Path(sys.argv[1]);M=json.loads((N/'manifest.json').read_text());LOCK=threading.RLock();PORTS=M['engine_ports'];leases={p:threading.BoundedSemaphore(8)for p in PORTS}
db=sqlite3.connect(N/'response-budget.sqlite3',check_same_thread=False,timeout=120,isolation_level=None);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL');db.execute('CREATE TABLE IF NOT EXISTS slots(id INTEGER PRIMARY KEY,method TEXT,task TEXT,started REAL,status TEXT,native_payload_sha TEXT)');db.commit()
if 'native_payload_sha'not in [r[1]for r in db.execute('PRAGMA table_info(slots)')]:db.execute('ALTER TABLE slots ADD COLUMN native_payload_sha TEXT');db.commit()
assert not(N/'request-starts.jsonl').exists(),'Sampled relay must not restart automatically'
def append(name,x):
 with LOCK:
  with(N/name).open('a')as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
@contextmanager
def shared_lease(port,n=1):
 folder=Path(M['resource_queue'])/'engine-lease-files';folder.mkdir(exist_ok=True)
 handles=[];allocator=(folder/('%s-allocator.lock'%port)).open('a')
 try:
  fcntl.flock(allocator,fcntl.LOCK_EX)
  for slot in range(8):
   f=(folder/('%s-%s.lock'%(port,slot))).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
   except BlockingIOError:f.close()
   if len(handles)==n:break
  while len(handles)<n:
   for f in handles:fcntl.flock(f,fcntl.LOCK_UN);f.close()
   handles=[];time.sleep(.05)
   for slot in range(8):
    f=(folder/('%s-%s.lock'%(port,slot))).open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
    except BlockingIOError:f.close()
    if len(handles)==n:break
  fcntl.flock(allocator,fcntl.LOCK_UN)
  yield
 finally:
  for f in handles:fcntl.flock(f,fcntl.LOCK_UN);f.close()
  allocator.close()
def post(port,path,payload,timeout):
 q=urllib.request.Request(f'http://127.0.0.1:{port}/{path}',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Connection':'close'})
 with urllib.request.urlopen(q,timeout=timeout)as f:return json.load(f)
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,status,obj):
  data=json.dumps(obj).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.send_header('Connection','close');self.end_headers();self.wfile.write(data)
 def do_GET(self):
  if self.path=='/health':return self.send(200,dict(pid=os.getpid(),method=M['method'],engine_ports=PORTS,context=M['context_limit'],limit=M['task_response_limit']))
  if self.path.endswith('/models'):return self.send(200,dict(data=[dict(id=M['model'],object='model')]))
  self.send(404,{})
 def do_POST(self):
  start=time.time();cid=None;raw=None;request=None;tid=None
  try:
   parts=self.path.strip('/').split('/');method,tid=parts[:2]
   assert tid in M['task_ids']and self.path.endswith('/chat/completions');assert method==M['native_method'];assert int(self.headers['Content-Length'])<64*1024*1024
   raw_wire=self.rfile.read(int(self.headers['Content-Length']));raw=json.loads(raw_wire);n=int(raw.get('n')or 1);assert 1<=n<=8
   with LOCK:
    reserved_header=self.headers.get('X-SR-Reservation')
    if M.get('require_native_client_reservation'):
     assert reserved_header,'Native client must reserve a charged slot before transport'
     cid=int(reserved_header);slot=db.execute('SELECT method,task,status,native_payload_sha FROM slots WHERE id=?',(cid,)).fetchone()
     assert slot is not None and slot[0]==method and slot[1]==tid and slot[2]=='reserved_or_uncertain'and slot[3]==hashlib.sha256(raw_wire).hexdigest(),'Native pre-transport reservation/wire mismatch; fail closed'
     append('request-starts.jsonl',dict(call_id=cid,method=method,task_id=tid,epoch=start,original_native_payload=raw,native_payload_sha256=slot[3],already_reserved_before_transport=True))
    else:
     count=db.execute('SELECT count(*) FROM slots WHERE task=?',(tid,)).fetchone()[0]
     if M['task_response_limit']and count>=M['task_response_limit']:return self.send(429,dict(error=dict(message='Original task-global1000 charged response ceiling')))
     cid=db.execute('SELECT coalesce(max(id),0)+1 FROM slots').fetchone()[0]
     append('request-starts.jsonl',dict(call_id=cid,method=method,task_id=tid,epoch=start,original_native_payload=raw,native_payload_sha256=hashlib.sha256(json.dumps(raw,sort_keys=True,ensure_ascii=False).encode()).hexdigest()))
     db.execute('INSERT INTO slots(id,method,task,started,status)VALUES(?,?,?,?,?)',(cid,method,tid,start,'reserved_or_uncertain'));db.commit()
    task_request_index=db.execute('SELECT count(*) FROM slots WHERE task=?',(tid,)).fetchone()[0]-1
   port=PORTS[(cid-1)%len(PORTS)]
   request={k:v for k,v in raw.items()if k not in ['model','stream','api_key','url']};request.update(model=M['model'],stream=False);request['seed']=(int(M['task_seeds'][tid])+task_request_index*1000003)%(2**31);request['chat_template_kwargs']=dict(request.get('chat_template_kwargs')or{},enable_thinking=False)
   if not any(m['role']=='user'for m in request['messages']):request['messages']=request['messages']+[dict(role='user',content='')]
   append('transport-ledger.jsonl',dict(phase='RESERVED',call_id=cid,task_id=tid,method=method,port=port,epoch=time.time(),charged=True,n=n))
   with shared_lease(port,n):
    token={k:v for k,v in request.items()if k in ['model','messages','tools','chat_template_kwargs']};token['add_generation_prompt']=True
    count=post(port,'tokenize',token,60)['count'];room=M['context_limit']-count-8
    if M['method'] in ['restart','coevo','evosr']:
     if room<1:raise ValueError('Original131072 context exceeded; no truncation')
     request['max_tokens']=min(int(request.get('max_tokens')or request.pop('max_completion_tokens',0)or M['context_limit']),room)
    else:
     assert request.get('max_tokens')==1024
     if room<1024:raise ValueError('Original131072 context exceeded; no truncation')
    append('forwarded-requests.jsonl',dict(call_id=cid,task_id=tid,method=method,port=port,epoch=time.time(),request=request,token_count=count))
    response=post(port,'v1/chat/completions',request,None)
   append('task-coder-transcript.jsonl',dict(call_id=cid,task_id=tid,method=method,port=port,request=request,response=response,status=200,started_epoch=start,finished_epoch=time.time(),elapsed_seconds=time.time()-start))
   with LOCK:db.execute('UPDATE slots SET status=?WHERE id=?',('returned',cid));db.commit()
   append('transport-ledger.jsonl',dict(phase='RETURNED',call_id=cid,task_id=tid,method=method,epoch=time.time(),usage=response.get('usage',{}),actual_assistant_responses=len(response['choices']),charged=True,n=n))
   try:self.send(200,response)
   except Exception as e:append('client-delivery-errors.jsonl',dict(call_id=cid,task_id=tid,error=repr(e),actual_return_already_recorded=True))
  except Exception as e:
   if tid in M['task_ids']:
    fault=N/'owned-transport-failures'/(tid+'.json')
    if not fault.exists():fault.write_text(json.dumps(dict(phase='ISOLATED_NEEDS_ACTION',call_id=cid,task_id=tid,error=repr(e),epoch=time.time(),original_charge_retained=True,no_new_reservation_after_fault=True),indent=2))
   append('transport-ledger.jsonl',dict(phase='UNCERTAIN',call_id=cid,task_id=tid,method=M['method'],epoch=time.time(),error=repr(e),traceback=traceback.format_exc(),charged_unknown_nonzero=True))
   append('task-coder-transcript.jsonl',dict(call_id=cid,task_id=tid,request=request,status=502,error=repr(e),started_epoch=start,finished_epoch=time.time()))
   try:self.send(502,dict(error=dict(message=repr(e))))
   except Exception:pass
class Server(ThreadingHTTPServer):
 request_queue_size=1024
 daemon_threads=True
Server(('127.0.0.1',M['relay_port']),Handler).serve_forever()
