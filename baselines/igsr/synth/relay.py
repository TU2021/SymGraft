"""Fresh-TCP owned relay with durable original and forwarded payload journals."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
from pathlib import Path
import argparse,json,threading,time,traceback,os,hashlib,urllib.request,urllib.error,collections
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
MODEL=("@SYMGRAFT_RUNTIME_ROOT@/models/Qwen3.5-9B".replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT))
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--port',type=int,default=35011);a=p.parse_args();N=a.run
 serial=0;L=threading.RLock();counts=collections.Counter();leases=[threading.BoundedSemaphore(8)for _ in range(8)]
 original_boundary={}
 for line in (N/'failed-owned-system-only-template-01/request-starts.jsonl').read_text().splitlines():
  rr=json.loads(line);original_boundary[rr['task_id']]=rr['original_native_payload']
 recovered_seen=set()
 if (N/'transport-ledger.jsonl').exists():
  for line in (N/'transport-ledger.jsonl').read_text().splitlines():
   rr=json.loads(line);serial=max(serial,rr['call_id']or 0)
   if rr['phase']=='RESERVED':counts[rr['task_id']]+=1
 assert serial==4 and len(original_boundary)==4,'Only verified zero-model first-boundary relay continuation supported'

 ids={p.stem for p in(N/'public-tasks/synth').glob('*.json')};assert len(ids)==129
 def append(name,row):
  with L:
   with(N/name).open('a')as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
 def post(url,payload,timeout):
  req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Connection':'close'})
  with urllib.request.urlopen(req,timeout=timeout)as f:return json.load(f)
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*args):pass
  def send(self,status,obj):
   b=json.dumps(obj).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.send_header('Connection','close');self.end_headers();self.wfile.write(b)
  def do_GET(self):
   if self.path=='/health':return self.send(200,dict(pid=os.getpid(),model=MODEL,context=131072,counts=dict(counts)))
   if self.path.endswith('/models'):return self.send(200,dict(data=[dict(id=MODEL,object='model')]))
   self.send(404,{})
  def do_POST(self):
   nonlocal serial
   parts=self.path.strip('/').split('/');assert len(parts)>=4
   method,tid=parts[:2];cid=None;start=time.time();request=None
   try:
    assert method=='IGSR'and tid in ids and self.path.endswith('/chat/completions')
    raw=json.loads(self.rfile.read(int(self.headers['Content-Length'])));assert int(raw.get('n')or 1)==1
    if tid in original_boundary and tid not in recovered_seen:
     proof=json.loads((N/'results/synth'/tid/'first-boundary-offline-proof.json').read_text());assert proof['phase']=='PASS'
     assert raw==original_boundary[tid],'Live full pending native wire payload mismatch before model inference'
     digest=hashlib.sha256(json.dumps(raw,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
     assert digest==proof['passes'][0]['boundary_sha256']==proof['passes'][1]['boundary_sha256']
     target=N/'results/synth'/tid/'third-live-pending-payload-verified.json';target.write_text(json.dumps(dict(phase='PASS',epoch=time.time(),native_core_SDK_actual_wire_equal=True,boundary_sha256=digest,old_model_fit_prefix_empty=True,new_model_before_proof=0,old_uncertain_preserved=True),indent=2))
     recovered_seen.add(tid)

    with L:
     serial+=1;cid=serial
     if counts[tid]>=1000:return self.send(429,dict(error=dict(message='Original per-task response ceiling; no reset')))
     counts[tid]+=1
    index=(cid-1)%8;port=31001+index
    allowed={'messages','n','temperature','top_p','tools','tool_choice','response_format','stop','presence_penalty','frequency_penalty','parallel_tool_calls','seed','top_k','min_p','repetition_penalty','chat_template_kwargs'}
    request={k:v for k,v in raw.items()if k in allowed};request.update(model=MODEL,stream=False,max_tokens=int(raw.get('max_tokens')or raw.get('max_completion_tokens')or 131072))
    request['chat_template_kwargs']=dict(request.get('chat_template_kwargs')or{},enable_thinking=False)
    if not any(m['role']=='user'for m in request['messages']):
     request['messages']=request['messages']+[dict(role='user',content='')]

    append('request-starts.jsonl',dict(call_id=cid,task_id=tid,method=method,port=port,epoch=start,original_native_payload=raw,forwarded_pre_tokenize=request,charged=True))
    append('transport-ledger.jsonl',dict(call_id=cid,task_id=tid,phase='RESERVED',epoch=start,port=port,charged=True))
    with leases[index]:
     tokenize={k:v for k,v in request.items()if k in {'model','messages','tools','chat_template_kwargs'}};tokenize['add_generation_prompt']=True
     token_count=post(f'http://127.0.0.1:{port}/tokenize',tokenize,30)['count'];remaining=131072-token_count-8
     if remaining<1:raise ValueError('Native prompt exceeds original131072 context; no truncation')
     request['max_tokens']=min(request['max_tokens'],remaining)
     append('forwarded-requests.jsonl',dict(call_id=cid,task_id=tid,port=port,epoch=time.time(),full_forwarded_payload=request,token_count=token_count))
     response=post(f'http://127.0.0.1:{port}/v1/chat/completions',request,1200)
    append('task-coder-transcript.jsonl',dict(call_id=cid,method=method,task_id=tid,request=request,response=response,status=200,started_epoch=start,finished_epoch=time.time(),elapsed_seconds=time.time()-start))
    append('transport-ledger.jsonl',dict(call_id=cid,task_id=tid,phase='RETURNED',epoch=time.time(),usage=response.get('usage',{}),response_id=response.get('id'),charged=True))
    try:self.send(200,response)
    except Exception as exc:append('client-delivery-errors.jsonl',dict(call_id=cid,task_id=tid,error=repr(exc),actual_model_return_already_recorded=True))
   except Exception as exc:
    append('transport-ledger.jsonl',dict(call_id=cid,task_id=tid,phase='UNCERTAIN',epoch=time.time(),error=repr(exc),traceback=traceback.format_exc(),charged=True))
    append('task-coder-transcript.jsonl',dict(call_id=cid,task_id=tid,method=method,request=request,status=502,error=repr(exc),traceback=traceback.format_exc(),started_epoch=start,finished_epoch=time.time()))
    try:self.send(502,dict(error=dict(message=repr(exc))))
    except Exception:pass
 ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
if __name__=='__main__':main()

