"""Original native payloads, fresh TCP, full durable consumption, no hidden-score decisions."""
from pathlib import Path
import json,time,threading,urllib.request,os,argparse,sqlite3
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
class Server(ThreadingHTTPServer):
 request_queue_size=1024
 daemon_threads=True
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();N=Path(a.run);m=json.loads((N/'manifest.json').read_text());lock=threading.RLock();leases=[threading.BoundedSemaphore(8)for _ in range(8)]
 db=sqlite3.connect(N/'request-cost-ledger.sqlite3',check_same_thread=False);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL');db.execute('CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY,task TEXT,started REAL,status TEXT)');db.commit()
 def append(name,row):
  with lock:
   with(N/name).open('a')as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*args):pass
  def send(self,code,obj):
   raw=json.dumps(obj).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Connection','close');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
  def do_GET(self):
   if self.path=='/health':return self.send(200,{'phase':'READY','method':m['method'],'model':m['model']})
   if self.path.endswith('/models'):return self.send(200,{'data':[{'id':m['model']}]})
   self.send(404,{})
  def do_POST(self):
   started=time.time();cid=None;request=None;tid=None
   try:
    parts=self.path.strip('/').split('/');assert len(parts)>=4 and self.path.endswith('/chat/completions');method,tid=parts[:2];assert tid in m['task_ids'];assert method==m['method']
    native=json.loads(self.rfile.read(int(self.headers['Content-Length'])));assert int(native.get('n',1))==1
    append('request-starts.jsonl',dict(task_id=tid,method=method,full_original_native_payload=native,epoch=started,before_reservation=True))
    with lock:
     # SRHarness cap is native R40xL25; enforce <=1000 actual responses including uncertain calls. CoEvo uses native50 generations, not a response cap.
     if method=='SRHarness'and db.execute('SELECT count(*) FROM calls WHERE task=?',(tid,)).fetchone()[0]>=1000:return self.send(429,{'error':{'message':'Native R40L25 actual-response ceiling reached; no retry/reset'}})
     cid=db.execute('INSERT INTO calls(task,started,status) VALUES(?,?,?)',(tid,started,'reserved_or_uncertain')).lastrowid;db.commit()
    append('transport-ledger.jsonl',dict(phase='RESERVED',call_id=cid,task_id=tid,epoch=time.time(),charged=True))
    request={k:v for k,v in native.items()if k not in ['api_key','url','stream']};request.update(model=m['model'],stream=False);request['chat_template_kwargs']=dict(request.get('chat_template_kwargs')or{},enable_thinking=False)
    if not any(x['role']=='user'for x in request['messages']):request['messages']=request['messages']+[{'role':'user','content':''}]
    engine=(cid-1)%8;port=m['engine_ports'][engine]
    with leases[engine]:
     tok={k:request[k]for k in ['model','messages','tools','chat_template_kwargs']if k in request};tok['add_generation_prompt']=True
     q=urllib.request.Request('http://127.0.0.1:%d/tokenize'%port,data=json.dumps(tok).encode(),headers={'Content-Type':'application/json','Connection':'close'})
     with urllib.request.urlopen(q,timeout=60)as f:count=json.load(f)['count']
     remaining=m['context_limit']-count-8;assert remaining>0,'Native prompt exceeds fixed context; no truncation'
     requested=int(native.get('max_tokens')or native.get('max_completion_tokens')or m['context_limit']);request.pop('max_completion_tokens',None);request['max_tokens']=min(requested,remaining)
     append('forwarded-requests.jsonl',dict(call_id=cid,task_id=tid,full_forwarded_payload=request,token_count=count,epoch=time.time(),native_context_remaining_rule=True))
     q=urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions'%port,data=json.dumps(request).encode(),headers={'Content-Type':'application/json','Connection':'close'})
     with urllib.request.urlopen(q,timeout=None)as f:response=json.load(f)
    append('task-coder-transcript.jsonl',dict(call_id=cid,task_id=tid,method=method,request=request,response=response,status=200,started_epoch=started,finished_epoch=time.time(),port=port))
    with lock:db.execute('UPDATE calls SET status=? WHERE id=?',('returned',cid));db.commit()
    append('transport-ledger.jsonl',dict(phase='RETURNED',call_id=cid,task_id=tid,usage=response.get('usage'),epoch=time.time(),charged=True));self.send(200,response)
   except Exception as e:
    append('transport-ledger.jsonl',dict(phase='UNCERTAIN',call_id=cid,task_id=tid,error=repr(e),epoch=time.time(),charged=cid is not None));append('task-coder-transcript.jsonl',dict(call_id=cid,task_id=tid,status=502,error=repr(e),request=request,started_epoch=started,finished_epoch=time.time()));self.send(502,{'error':{'message':repr(e)}})
 Server(('127.0.0.1',m['relay_port']),Handler).serve_forever()
if __name__=='__main__':main()
