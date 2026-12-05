"""Fail closed on owned HTTP transport faults; preserve full native wire requests before serving."""
import json,os,time,uuid
from pathlib import Path
class TransportFault(BaseException):pass
def install(out,relay_port):
 import requests
 out=Path(out);original=requests.Session.send
 def append(name,row):
  with(out/name).open('a')as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
 def send(self,request,**kw):
  if not(request.url.startswith('http://localhost:'+str(relay_port)+'/')or request.url.startswith('http://127.0.0.1:'+str(relay_port)+'/')):return original(self,request,**kw)
  raw=request.body.decode()if isinstance(request.body,bytes)else request.body;key=uuid.uuid4().hex
  append('native-wire-starts.jsonl',dict(key=key,url=request.url,raw_payload=raw,epoch=time.time(),before_serving=True))
  request.headers['Connection']='close';kw['timeout']=(30,None)
  try:
   result=original(self,request,**kw);result.raise_for_status();append('native-wire-status.jsonl',dict(key=key,status='RETURNED',epoch=time.time(),status_code=result.status_code));return result
  except Exception as e:
   append('native-wire-status.jsonl',dict(key=key,status='UNCERTAIN',error=repr(e),epoch=time.time(),charged_unknown_nonzero=True));raise TransportFault(str(e))from e
 requests.Session.send=send
