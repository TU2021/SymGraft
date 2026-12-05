"""Durable per-task response ceilings and usage accounting for local Coder."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
import argparse, collections, json, threading, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = ('@SYMGRAFT_RUNTIME_ROOT@/models/Qwen3-Coder-30B-A3B-Instruct'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--port', type=int, default=34885)
    p.add_argument('--task-responses', type=int, default=0)
    p.add_argument('--context-limit',type=int,default=131072)
    a = p.parse_args()
    from pathlib import Path
    run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    reservation = run / 'request-reservations.jsonl'
    transcript = run / 'task-coder-transcript.jsonl'
    counts = collections.Counter(); serial = 0; lock = threading.Lock()
    if reservation.exists():
        for line in reservation.read_text().splitlines():
            try:
                row = json.loads(line); counts[row['key']] += row['n']; serial = max(serial, row['call_id'])
            except json.JSONDecodeError:
                pass
    def append(path, row):
        with lock:
            with path.open('a') as f: f.write(json.dumps(row, ensure_ascii=False) + '\n')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def send(self, status, obj):
            raw = json.dumps(obj).encode(); self.send_response(status)
            self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(raw)))
            self.end_headers(); self.wfile.write(raw)
        def do_GET(self):
            if self.path == '/health':
                return self.send(200, dict(calls=serial, tasks=len(counts), model=MODEL, task_response_limit=a.task_responses))
            if self.path.endswith('/models'): return self.send(200, dict(data=[dict(id=MODEL, object='model')]))
            self.send(404, dict(error=dict(message='Unknown route')))
        def do_POST(self):
            nonlocal serial
            parts = self.path.strip('/').split('/')
            if len(parts) < 4 or not self.path.endswith('/chat/completions'):
                return self.send(404, dict(error=dict(message='Method/task route required')))
            method, task = parts[:2]; key = method + '/' + task
            start = time.time(); call_id = None; request = None
            try:
                raw = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                n = max(1, int(raw.get('n') or 1))
                with lock:
                    if a.task_responses and counts[key] + n > a.task_responses:
                        return self.send(429, dict(error=dict(message='Fixed per-task response ceiling reached')))
                    serial += 1; call_id = serial; counts[key] += n
                    with reservation.open('a') as f:
                        f.write(json.dumps(dict(call_id=serial, key=key, n=n, epoch=start)) + '\n')
                allowed = {'messages','n','temperature','top_p','tools','tool_choice','response_format','stop','presence_penalty','frequency_penalty','parallel_tool_calls','seed','top_k','min_p','repetition_penalty','chat_template_kwargs'}
                request = {k:v for k,v in raw.items() if k in allowed}
                request.update(model=MODEL, stream=False, max_tokens=int(raw.get('max_tokens') or raw.get('max_completion_tokens') or a.context_limit))
                port = 30901 + (call_id - 1) % 8
                # Use the serving tokenizer, including tool schemas; never silently truncate native prompts.
                token_request = {k:v for k,v in request.items() if k in {'model','messages','tools','chat_template_kwargs'}}
                token_request['add_generation_prompt'] = True
                try:
                    q = urllib.request.Request(f'http://127.0.0.1:{port}/tokenize',data=json.dumps(token_request).encode(),headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(q,timeout=30) as f: token_count=json.load(f)['count']
                    remaining = a.context_limit - token_count - 8
                    if remaining < 1: raise ValueError(f'Native prompt exceeds fixed{a.context_limit} context limit')
                    request['max_tokens'] = min(request['max_tokens'], remaining)
                except urllib.error.HTTPError as e:
                    if e.code not in {404,422}: raise
                q = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(q,timeout=1200) as f: response=json.load(f)
                append(transcript,dict(call_id=call_id,method=method,task_id=task,request=request,response=response,status=200,started_epoch=start,finished_epoch=time.time(),elapsed_seconds=time.time()-start))
                self.send(200,response)
            except Exception as e:
                error = str(e) if isinstance(e,ValueError) else type(e).__name__
                if isinstance(e,urllib.error.HTTPError): error += ' HTTP ' + str(e.code)
                append(transcript,dict(call_id=call_id,method=method,task_id=task,request=request,status=502,error=error,started_epoch=start,finished_epoch=time.time(),elapsed_seconds=time.time()-start))
                self.send(502,dict(error=dict(message=error)))
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__ == '__main__': main()
