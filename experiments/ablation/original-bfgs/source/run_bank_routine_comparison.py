"""Frozen V7 bank generation followed by same-task Coder evaluation."""
import asyncio,copy,datetime,json,os,signal,subprocess,sys,time,urllib.request,shutil,fcntl
from pathlib import Path
ROOT=Path(os.environ['SYMGRAFT_RUNTIME_ROOT'])
BASE=ROOT/'runs/coder-paired-1024-1plus1-20260927-v2'
RUN=ROOT/'runs/coder-v8-routine-comparison-20260928'
PORT=30159
PYTHON=ROOT/'envs/train/bin/python'
PROMPT=Path(__file__).with_name('experience_card_v8_routine_system.txt')
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False));q.replace(p)
def status(state,**kw):
 save(RUN/'status.json',dict(state=state,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),**kw))
def episode(i):return read(BASE/'episodes'/f'task-{i:02d}.json')
def start(model,stage):
 used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
 assert all(int(x)<1024 for x in used.splitlines()),'GPUs occupied'
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
 env['PATH']=str(PYTHON.parent)+':/usr/local/cuda/bin:'+env['PATH']
 cmd=[str(PYTHON),'-m','vllm.entrypoints.openai.api_server','--model',str(model),'--tensor-parallel-size','8','--gpu-memory-utilization','0.8','--max-model-len','131072' if stage=='cards' else '32768','--max-num-seqs','4' if stage=='cards' else '16','--max-num-batched-tokens','2048','--dtype','bfloat16','--generation-config','vllm','--host','127.0.0.1','--port',str(PORT)]
 if stage=='cards':cmd+=['--language-model-only','--default-chat-template-kwargs','{"enable_thinking":false}']
 else:cmd+=['--tool-call-parser','qwen3_coder','--enable-auto-tool-choice']
 save(RUN/f'{stage}-command.json',cmd);status('STARTING_'+stage.upper())
 log=(RUN/f'{stage}-server.log').open('a');p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close()
 try:
  for _ in range(240):
   if p.poll() is not None:raise RuntimeError('Server exited: '+stage)
   try:urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health',timeout=2);return p
   except Exception:time.sleep(5)
  raise TimeoutError(stage)
 except:stop(p);raise

def stop(p):
 if p.poll() is None:
  os.killpg(p.pid,signal.SIGTERM)
  try:p.wait(timeout=40)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
 time.sleep(5)

def packet(i):
 a,b=episode(2*i),episode(2*i+1)
 assert a['task_id']==b['task_id']
 def compact(d):
  return dict(timeline=[dict(turn=t['turn'],assistant=t['response']['choices'][0]['message'],tool_results=[h for h in d['tool_history'] if h['turn']==t['turn']]) for t in d['turns']],terminal=d['terminal'])
 return dict(task=a['turns'][0]['request']['messages'][1]['content'],unguided=compact(a),reference_guided=compact(b),reference_equation=b['reference_expression'])

async def cards():
 from openai import AsyncOpenAI
 from transformers import AutoTokenizer
 model=ROOT/'models/Qwen3.8-27B';tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
 client=AsyncOpenAI(base_url=f'http://127.0.0.1:{PORT}/v1',api_key='EMPTY',max_retries=2);sem=asyncio.Semaphore(4);done=0
 async def one(i):
  nonlocal done
  async with sem:
   out=RUN/'cards'/f'{i:04d}.json'
   if not out.exists():
    messages=[dict(role='system',content=PROMPT.read_text()),dict(role='user',content=json.dumps(packet(i),ensure_ascii=False))]
    encoded=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False);n=len(encoded['input_ids'] if hasattr(encoded,'keys') else encoded);assert n+4096<=131072,(i,n)
    req=dict(model=str(model),messages=messages,temperature=.7,top_p=.8,presence_penalty=1.5,max_tokens=4096,seed=20260928+i,response_format={'type':'json_schema','json_schema':{'name':'experience_card','strict':True,'schema':{'type':'object','properties':{k:({'type':'string','enum':['successful_strategy','failure_to_avoid']} if k=='kind' else {'type':'string','minLength':1}) for k in ['title','kind','retrieval_text','experience']},'required':['title','kind','retrieval_text','experience'],'additionalProperties':False}}},extra_body=dict(top_k=20,min_p=0.,repetition_penalty=1.,chat_template_kwargs={'enable_thinking':False}))
    save(RUN/'card-requests'/f'{i:04d}.json',req)
    for attempt in range(3):
     req['seed']=20260928+i+attempt*10000
     response=await client.chat.completions.create(**req,timeout=1800);save(RUN/'card-responses'/f'{i:04d}-{attempt}.json',response.model_dump())
     try:
      card=json.loads(response.choices[0].message.content)
      assert set(card)=={'title','kind','retrieval_text','experience'} and all(isinstance(v,str) and v.strip() for v in card.values())
      assert card['kind'] in ['successful_strategy','failure_to_avoid'];save(out,card);break
     except (ValueError,AssertionError,TypeError):
      if attempt==2:raise
   done+=1;status('GENERATING_CARDS',completed=done,total=1024);print('card',i,done,flush=True)
 try:await asyncio.gather(*(one(i) for i in range(1024)))
 finally:await client.close()

async def evaluate():
 from openai import AsyncOpenAI
 from transformers import AutoTokenizer
 from s1sr.aligned_inference import run_episode
 model=ROOT/'models/Qwen3-Coder-30B-A3B-Instruct';tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
 manifest=read(BASE/'manifest.json');cfg=manifest['configuration'];schemas=read(BASE/'tools.json')
 client=AsyncOpenAI(base_url=f'http://127.0.0.1:{PORT}/v1',api_key='EMPTY',max_retries=0);sem=asyncio.Semaphore(16);done=0
 async def one(i):
  nonlocal done
  async with sem:
   path=RUN/'episodes'/f'task-{i:02d}.json'
   old=read(path) if path.exists() else {}
   if not old.get('terminal') or old.get('finish_reason') in ['api_error','tool_error']:
    base=episode(2*i);messages=copy.deepcopy(base['turns'][0]['request']['messages'])
    marker='\n\nYou have at most 20 assistant responses.'
    assert marker in messages[0]['content'];messages[0]['content']=messages[0]['content'].split(marker)[0]
    card=read(RUN/'cards'/f'{i:04d}.json')
    messages.append(dict(role='user',content='Optional modeling experience:\n'+json.dumps(card,ensure_ascii=False)+'\nUse this experience when useful. Check its suggestions against the data with the available tools.'))
    folder=BASE/'data'/base['task_id']
    task=dict(index=i,task_id=base['task_id'],source=base['source'],messages=messages,ground_truth=dict(fit_path=str(folder/'fit.npz'),reward_path=str(folder/'reward.npz')))
    for attempt in range(3):
     rec=await run_episode(task,client,str(model),schemas,dict(cfg,seed=base['sampling_seed'],_tokenizer=tok),RUN/'episodes')
     if rec.get('finish_reason') not in ['api_error','tool_error']:break
     save(RUN/'failed-attempts'/f'{i}-{attempt}.json',rec)
    if rec.get('finish_reason') in ['api_error','tool_error']:raise RuntimeError(f'Episode {i} infrastructure failure')
   done+=1;status('EVALUATING',completed=done,total=1024);print('eval',i,done,flush=True)
 try:await asyncio.gather(*(one(i) for i in range(1024)))
 finally:await client.close()

def summarize():
 rows=[]
 for i in range(1024):
  a=episode(2*i);b=read(RUN/'episodes'/f'task-{i:02d}.json')
  rows.append(dict(index=i,task_id=a['task_id'],before=a['terminal']['score'],after=b['terminal']['score'],before_valid=a['terminal']['valid'],after_valid=b['terminal']['valid']))
 result=dict(tasks=1024,comparison='Same-task reference-informed experience assistance; not held-out transfer',rows=rows)
 for field in ['before','after']:
  result[field]=dict(mean_reward=sum(r[field] for r in rows)/1024,positive=sum(r[field]>0 for r in rows),valid=sum(r[field+'_valid'] for r in rows))
 result['mean_delta']=result['after']['mean_reward']-result['before']['mean_reward']
 result.update(improved=sum(r['after']>r['before']+1e-8 for r in rows),worsened=sum(r['after']<r['before']-1e-8 for r in rows),unchanged=sum(abs(r['after']-r['before'])<=1e-8 for r in rows))
 save(RUN/'comparison.json',result);status('COMPLETED',completed=1024,total=1024,summary={k:v for k,v in result.items() if k!='rows'})

def main():
 RUN.mkdir(parents=True,exist_ok=True)
 with (RUN/'pipeline.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  snapshot=RUN/'source-snapshot'
  if not snapshot.exists():shutil.copytree(BASE/'source-snapshot',snapshot)
  shutil.copy2(__file__,RUN/'pipeline.py');shutil.copy2(PROMPT,RUN/PROMPT.name)
  sys.path.insert(0,str(snapshot));(RUN/'episodes').mkdir(exist_ok=True)
  save(RUN/'manifest.json',dict(baseline=str(BASE),host='g0003',tp=8,tasks=1024,card_model='Qwen3.8-27B',solver='Qwen3-Coder-30B-A3B-Instruct',prompt='V8-routine',training_updates=0,authorization='User approved paired-card generation and same-task evaluation, then requested all eight GPUs.',budget=read(BASE/'manifest.json')['configuration'],data_and_executor='Unchanged from baseline, including pre-existing invalid data/header cases; no silent filtering.'))
  try:
   for stage,model,fn in [('cards','Qwen3.8-27B',cards),('evaluation','Qwen3-Coder-30B-A3B-Instruct',evaluate)]:
    if stage=='cards' and len(list((RUN/'cards').glob('*.json')))==1024:continue
    server=start(ROOT/'models'/model,stage)
    try:asyncio.run(fn())
    finally:stop(server)
   summarize()
  except Exception as e:status('FAILED',error=repr(e));raise
if __name__=='__main__':main()
