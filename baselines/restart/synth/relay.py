import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
from pathlib import Path
import argparse,json,threading,time,os,urllib.request,traceback,contextlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
MODEL=('@SYMGRAFT_RUNTIME_ROOT@/models/Qwen3.5-9B'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT))
class Server(ThreadingHTTPServer):request_queue_size=1024;daemon_threads=True

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--port',type=int,required=True);a=p.parse_args();N=a.run;M=json.loads((N/'manifest.json').read_text());ports=M['engine_ports'];lock=threading.RLock();serial=0;conditions=[threading.Condition()for _ in ports];available=[8]*len(ports)
 def append(name,x):
  with lock:
   with(N/name).open('a')as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
 def post(url,data,timeout):
  req=urllib.request.Request(url,data=json.dumps(data).encode(),headers={'Content-Type':'application/json','Connection':'close'})
  with urllib.request.urlopen(req,timeout=timeout)as f:return json.load(f)
 @contextlib.contextmanager
 def lease(i,n):
  assert 1<=n<=8
  with conditions[i]:
   while available[i]<n:conditions[i].wait()
   available[i]-=n
  try:yield
  finally:
   with conditions[i]:available[i]+=n;conditions[i].notify_all()
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*a):pass
  def send(self,status,obj):
   b=json.dumps(obj).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.send_header('Connection','close');self.end_headers();self.wfile.write(b)
  def do_GET(self):
   if self.path=='/health':return self.send(200,dict(pid=os.getpid(),calls=serial,method=M['method'],no_common_response_cap=True,engine_ports=ports))
   if self.path.endswith('/models'):return self.send(200,dict(data=[dict(id=MODEL,object='model')]))
   self.send(404,{})
  def do_POST(self):
   nonlocal serial
   cid=None;started=time.time();body=None;ident=self.headers.get('X-SR-Native-Request-ID')
   try:
    parts=self.path.strip('/').split('/');assert parts[0]==M['method']and parts[1]in M['task_ids']and self.path.endswith('/chat/completions');method,tid=parts[:2]
    raw=json.loads(self.rfile.read(int(self.headers['Content-Length'])));n=int(raw.get('n')or 1)
    with lock:serial+=1;cid=serial
    i=(cid-1)%len(ports);port=ports[i]
    append('request-starts.jsonl',dict(call_id=cid,native_request_id=ident,method=method,task_id=tid,original_native_payload=raw,epoch=started,port=port,n=n,charged=True))
    append('transport-ledger.jsonl',dict(call_id=cid,native_request_id=ident,method=method,task_id=tid,phase='RESERVED',n=n,epoch=started,charged=True))
    allowed={'messages','n','temperature','top_p','tools','tool_choice','response_format','stop','presence_penalty','frequency_penalty','parallel_tool_calls','seed','top_k','min_p','repetition_penalty','chat_template_kwargs'}
    body={k:v for k,v in raw.items()if k in allowed};body.update(model=MODEL,stream=False,max_tokens=int(raw.get('max_tokens')or raw.get('max_completion_tokens')or 131072));body['chat_template_kwargs']=dict(body.get('chat_template_kwargs')or{},enable_thinking=False)
    if not any(m['role']=='user'for m in body['messages']):body['messages']=body['messages']+[dict(role='user',content='')]
    with lease(i,n):
     token={k:v for k,v in body.items()if k in {'model','messages','tools','chat_template_kwargs'}};token['add_generation_prompt']=True;count=post('http://127.0.0.1:%d/tokenize'%port,token,30)['count'];remaining=131072-count-8;assert remaining>0,'Original native context exceeded; no truncation';body['max_tokens']=min(body['max_tokens'],remaining)
     append('forwarded-requests.jsonl',dict(call_id=cid,native_request_id=ident,task_id=tid,port=port,full_forwarded_payload=body,token_count=count,epoch=time.time()))
     response=post('http://127.0.0.1:%d/v1/chat/completions'%port,body,None)
    append('task-coder-transcript.jsonl',dict(call_id=cid,native_request_id=ident,method=method,task_id=tid,request=body,response=response,status=200,started_epoch=started,finished_epoch=time.time(),elapsed_seconds=time.time()-started))
    append('transport-ledger.jsonl',dict(call_id=cid,native_request_id=ident,task_id=tid,phase='RETURNED',n=len(response['choices']),usage=response.get('usage',{}),epoch=time.time(),charged=True))
    try:self.send(200,response)
    except Exception as e:append('client-delivery-errors.jsonl',dict(call_id=cid,error=repr(e),returned_already_charged=True,epoch=time.time()))
   except BaseException as e:
    append('transport-ledger.jsonl',dict(call_id=cid,native_request_id=ident,task_id=self.path.strip('/').split('/')[1]if len(self.path.strip('/').split('/'))>1 else None,phase='UNCERTAIN',n=(raw.get('n')or 1)if 'raw'in locals()else 1,error=repr(e),traceback=traceback.format_exc(),epoch=time.time(),charged=True))
    append('task-coder-transcript.jsonl',dict(call_id=cid,native_request_id=ident,task_id=parts[1]if 'parts'in locals()and len(parts)>1 else None,request=body,status=502,error=repr(e),started_epoch=started,finished_epoch=time.time()))
    try:self.send(502,dict(error=dict(message=repr(e))))
    except Exception:pass
 Server(('127.0.0.1',a.port),Handler).serve_forever()
if __name__=='__main__':main()
