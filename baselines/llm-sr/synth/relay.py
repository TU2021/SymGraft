"""Task-global response slots, shared engine leases, and complete consumption logs."""
import argparse,json,sqlite3,threading,time,urllib.request,urllib.error,os
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--port',type=int,required=True); a=p.parse_args()
    run=Path(a.run); model=json.loads((run/'manifest.json').read_text())['model']; mutex=threading.Lock(); leases=[threading.BoundedSemaphore(8) for _ in range(8)]
    db=sqlite3.connect(run/'response-budget.sqlite3',check_same_thread=False); db.execute('PRAGMA journal_mode=WAL'); db.execute('PRAGMA synchronous=FULL'); db.execute('CREATE TABLE IF NOT EXISTS slots(id INTEGER PRIMARY KEY,method TEXT,task TEXT,started REAL,status TEXT)'); db.commit()
    def log(row):
        with mutex:
            with (run/'transcript.jsonl').open('a') as f: f.write(json.dumps(row)+'\n'); f.flush(); os.fsync(f.fileno())
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def send(self,status,obj):
            data=json.dumps(obj).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path=='/health':
                with mutex: n=db.execute('SELECT count(*) FROM slots').fetchone()[0]
                return self.send(200,dict(reserved_responses=n,limit_per_task=1000,model=model))
            self.send(404,{})
        def do_POST(self):
            parts=self.path.strip('/').split('/'); started=time.time(); call_id=None; request=None
            if len(parts)<4 or parts[0] not in ['llmsr','lasr'] or not self.path.endswith('/chat/completions'): return self.send(404,{})
            method,task=parts[:2]
            try:
                raw=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if int(raw.get('n',1))!=1: raise ValueError('Native protocol requires one response per call')
                with mutex:
                    n=db.execute('SELECT count(*) FROM slots WHERE method=? AND task=?',(method,task)).fetchone()[0]
                    if n>=1000:
                        return self.send(429,dict(error=dict(message='Task-global 1000 response ceiling reached')))
                    call_id=db.execute('INSERT INTO slots(method,task,started,status) VALUES(?,?,?,?)',(method,task,started,'reserved_or_uncertain')).lastrowid; db.commit()
                request={k:v for k,v in raw.items() if k not in ['stream','model','api_key','url']}; request.update(model=model,stream=False)
                # No prompt or output truncation. Native max_tokens retained.
                engine=(call_id-1)%8; port=30901+engine
                with leases[engine]:
                    token_req={k:request[k] for k in ['model','messages','tools','chat_template_kwargs'] if k in request}; token_req['add_generation_prompt']=True
                    q=urllib.request.Request(f'http://localhost:{port}/tokenize',data=json.dumps(token_req).encode(),headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(q,timeout=60) as f: count=json.load(f)['count']
                    if count+int(request.get('max_tokens',1024))+8>131072: raise ValueError('Native context exceeds131072; no truncation performed')
                    q=urllib.request.Request(f'http://localhost:{port}/v1/chat/completions',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(q,timeout=1200) as f: response=json.load(f)
                log(dict(call_id=call_id,method=method,task_id=task,request=request,response=response,status=200,started_epoch=started,finished_epoch=time.time(),port=port))
                with mutex: db.execute('UPDATE slots SET status=? WHERE id=?',('returned',call_id)); db.commit()
                self.send(200,response)
            except Exception as e:
                log(dict(call_id=call_id,method=method,task_id=task,request=request,status=502,error=repr(e),started_epoch=started,finished_epoch=time.time()))
                self.send(502,dict(error=dict(message=repr(e))))
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__=='__main__': main()
