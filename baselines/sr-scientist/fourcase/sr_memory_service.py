"""CPU retrieval service for immutable bank snapshots; no model updates."""
import argparse,json,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
PREFIX='Instruct: Retrieve reusable equation-discovery experiences relevant to the observed data pattern or fitting difficulty.\nQuery:'

class BankIndex:
 def __init__(self,root,folder):
  self.folder=Path(folder);self.cache={};self.lock=threading.Lock();torch.set_num_threads(8)
  model=Path(root)/'models/Qwen3-Embedding-0.6B'
  self.tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True,padding_side='left')
  self.model=AutoModel.from_pretrained(model,local_files_only=True,torch_dtype=torch.float32).eval()
 def encode(self,text):
  with self.lock,torch.inference_mode():
   batch=self.tokenizer([text],padding=True,return_tensors='pt',truncation=False)
   if batch['input_ids'].shape[1]>32768:raise ValueError('Embedding input too long')
   return torch.nn.functional.normalize(self.model(**batch).last_hidden_state[:,-1,:],p=2,dim=1).numpy()[0]
 def search(self,query,version):
  if not isinstance(version,str) or not version or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in version):raise ValueError('Invalid version')
  if not isinstance(query,str) or not query.strip() or len(query)>2000:raise ValueError('Invalid query')
  if version not in self.cache:
   bank=json.loads((self.folder/f'{version}.json').read_text())
   if bank['version']!=version:raise ValueError('Version mismatch')
   cards=bank['cards'];keys=list(cards);vectors=np.load(self.folder/f'{version}.npy')
   if vectors.shape!=(len(keys),1024) or not np.isfinite(vectors).all():raise ValueError('Invalid index')
   # Index row ordering is explicitly saved, rather than relying on JSON key serialization.
   keys=json.loads((self.folder/f'{version}.keys.json').read_text())
   if len(keys)!=len(cards) or set(keys)!=set(cards):raise ValueError('Index/card IDs mismatch')
   self.cache[version]=(cards,keys,vectors)
  cards,keys,vectors=self.cache[version];scores=vectors@self.encode(PREFIX+query)
  top=np.argsort(-scores,kind='stable')[:3]
  return dict(valid=True,bank_version=version,experiences=[dict(card_id=keys[j],similarity=float(scores[j]),**cards[keys[j]]['card']) for j in top])

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--bank-dir',required=True);parser.add_argument('--port',type=int,default=30166);args=parser.parse_args()
 index=BankIndex(args.root,args.bank_dir)
 class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
   self.send_response(200);self.end_headers();self.wfile.write(b'{"healthy":true}')
  def do_POST(self):
   try:
    req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
    result=index.search(req['query'],req['bank_version']);code=200
   except Exception as exc:result=dict(valid=False,error=repr(exc));code=500
   body=json.dumps(result).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
 ThreadingHTTPServer(('0.0.0.0',args.port),Handler).serve_forever()
if __name__=='__main__':main()
