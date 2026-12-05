"""Autonomous experience retrieval: V7/V8 x inclusive/source-excluded banks."""
import asyncio,copy,fcntl,hashlib,json,os,shutil,sys,threading,time,subprocess
from pathlib import Path
import run_bank_routine_comparison as infra
ROOT=infra.ROOT;BASE=infra.BASE;RUN=ROOT/'runs/coder-retrieval-four-groups-20260928'
infra.RUN=RUN;infra.PORT=30163
MODEL=ROOT/'models/Qwen3-Coder-30B-A3B-Instruct'
EMBED=ROOT/'models/Qwen3-Embedding-0.6B'
GROUPS=['v7_inclusive','v7_excluded','v8_inclusive','v8_excluded']
PILOT=[0,128,256,384,512,640,768,896]
SCHEMA={'type':'function','function':{'name':'search_experience','description':'Search a bank of modeling experiences for an approach relevant to the current data pattern or fitting difficulty. Optional: call when a reusable diagnostic or search method would help. You may search at most twice per episode. Returns the three most similar experiences, which are suggestions to test, not verified answers.','parameters':{'type':'object','properties':{'query':{'type':'string','description':'An English description of the observed relationship, residual pattern, or fitting difficulty and the modeling help needed; maximum 2000 characters.'}},'required':['query'],'additionalProperties':False}}}
INSTRUCTION='\n\nYou also have an optional search_experience tool. When prior modeling experience could help you choose an analysis or improve a candidate, describe your current problem in an English query and search the bank. You may search before or after analyzing the data. Decide yourself whether retrieval is useful; it is not mandatory. You may call it at most twice, within the same total response and token budget. Retrieved experiences may be inappropriate: check suggestions with data_analyzer and equation_evaluator. On the final response call equation_evaluator, not search_experience.'
def save(p,x):infra.save(p,x)
def read(p):return infra.read(p)
def status(s,**kw):infra.status(s,**kw)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Retrieval:
 def __init__(self):
  import torch,numpy as np
  from transformers import AutoTokenizer,AutoModel
  self.torch=torch;self.np=np;torch.set_num_threads(8)
  self.tok=AutoTokenizer.from_pretrained(EMBED,local_files_only=True,padding_side='left')
  self.model=AutoModel.from_pretrained(EMBED,local_files_only=True,torch_dtype=torch.float32).eval()
  self.lock=threading.Lock();self.cards={};self.vectors={}
  tasks=read(BASE/'manifest.json')['tasks'];self.tasks=tasks
  self.family=list(range(1024))
  save(RUN/'source-groups.json',dict(families=self.family,rule='Exclude only the current task_id. Same-expression tasks with different IDs remain eligible, per user correction.'))
  for version,folder in [('v7','coder-self-v7-bank-comparison-20260928'),('v8','coder-self-v8-routine-comparison-20260928')]:
   cards=[read(ROOT/'runs'/folder/'cards'/f'{i:04d}.json') for i in range(1024)]
   save(RUN/'banks'/f'{version}.json',cards);self.cards[version]=cards
   path=RUN/'banks'/f'{version}.npy'
   if path.exists():self.vectors[version]=np.load(path)
   else:
    chunks=[]
    for j in range(0,1024,16):
     chunks.append(self.encode([c['title']+'\n'+c['retrieval_text'] for c in cards[j:j+16]]));status('BUILDING_INDEX',bank=version,completed=j+16,total=1024)
    self.vectors[version]=np.concatenate(chunks);np.save(path,self.vectors[version])
  import collections
  audits={}
  for version,cards in self.cards.items():
   full=collections.Counter(json.dumps(c,sort_keys=True) for c in cards);keys=collections.Counter(c['title']+'\n'+c['retrieval_text'] for c in cards)
   audits[version]=dict(exact_card_duplicate_groups=sum(n>1 for n in full.values()),exact_index_duplicate_groups=sum(n>1 for n in keys.values()))
  save(RUN/'duplicate-audit.json',audits)
  assert all(v.shape==(1024,1024) for v in self.vectors.values())
  assert all(np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5) for v in self.vectors.values())
  # Check source exclusion and ranking through the actual retrieval implementation.
  for version in ['v7','v8']:
   for i in [0,128,512,896]:
    result=self.search(version,i,True,self.cards[version][i]['retrieval_text'])
    assert len(result['experiences'])==3
    assert all(self.family[int(c['card_id'].split('-')[-1])]!=self.family[i] for c in result['experiences'])
  save(RUN/'retrieval-tests.json',dict(passed=True,dimensions=1024,source_exclusion_checked=True,normalized_vectors=True))
 def encode(self,texts):
  with self.lock,self.torch.inference_mode():
   b=self.tok(texts,padding=True,return_tensors='pt',truncation=False)
   assert b['input_ids'].shape[1]<=32768
   y=self.model(**b).last_hidden_state[:,-1,:]
   return self.torch.nn.functional.normalize(y,p=2,dim=1).numpy()
 def search(self,version,index,exclude,query):
  prefix='Instruct: Retrieve reusable equation-discovery experiences relevant to the observed data pattern or fitting difficulty.\nQuery:'
  q=self.encode([prefix+query])[0];scores=self.vectors[version]@q
  allowed=[j for j in range(1024) if not exclude or self.family[j]!=self.family[index]]
  top=sorted(allowed,key=lambda j:(-float(scores[j]),j))[:3]
  return dict(valid=True,experiences=[dict(card_id=f'{version}-{j:04d}',similarity=float(scores[j]),**self.cards[version][j]) for j in top])

def summarize(group):
 rows=[]
 for f in sorted((RUN/group/'episodes').glob('*.json')):
  d=read(f)
  if not d.get('terminal'):continue
  i=d['index'];a=infra.episode(2*i);calls=[h for h in d['tool_history'] if h['tool']=='search_experience'];valid=[h for h in calls if h['result'].get('valid')]
  hits=[c['card_id'] for h in valid for c in h['result']['experiences']]
  rows.append(dict(index=i,before=a['terminal']['score'],after=d['terminal']['score'],valid=d['terminal']['valid'],search_calls=len(calls),successful_searches=len(valid),retrieved_cards=hits,self_hit=any(int(c.split('-')[-1])==i for c in hits),source_hit=any(RETRIEVER.family[int(c.split('-')[-1])]==RETRIEVER.family[i] for c in hits),evaluated_after_search=any(h['tool']=='equation_evaluator' and h['result'].get('valid') and h['turn']>min((x['turn'] for x in valid),default=100) for h in d['tool_history']),finish_reason=d['finish_reason'],completion_tokens=d.get('total_completion_tokens'),wall_seconds=d.get('wall_seconds')))
 n=len(rows)
 out=dict(group=group,completed=n,mean_reward=sum(r['after'] for r in rows)/n if n else None,positive=sum(r['after']>0 for r in rows),retrieval_episodes=sum(r['successful_searches']>0 for r in rows),continued_with_valid_evaluation=sum(r['evaluated_after_search'] for r in rows),self_hit_episodes=sum(r['self_hit'] for r in rows),source_hit_episodes=sum(r['source_hit'] for r in rows),improved=sum(r['after']>r['before']+1e-8 for r in rows),worsened=sum(r['after']<r['before']-1e-8 for r in rows),rows=rows)
 if group.endswith('excluded'):assert out['source_hit_episodes']==0
 save(RUN/group/'comparison.json',out);return out

async def evaluate(group,indices,phase):
 from openai import AsyncOpenAI
 from transformers import AutoTokenizer
 from s1sr.aligned_inference import run_episode
 from s1sr.tool_runtime import execute_project_tool
 version=group.split('_')[0];exclude=group.endswith('excluded');folder=RUN/group/'episodes';folder.mkdir(parents=True,exist_ok=True)
 tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);cfg=read(BASE/'manifest.json')['configuration'];schemas=read(BASE/'tools.json')+[SCHEMA]
 client=AsyncOpenAI(base_url=f'http://127.0.0.1:{infra.PORT}/v1',api_key='EMPTY',max_retries=0);sem=asyncio.Semaphore(16);completed=0
 async def one(i):
  nonlocal completed
  async with sem:
   p=folder/f'task-{i:02d}.json';old=read(p) if p.exists() else {}
   if not old.get('terminal') or old['finish_reason'] in ['api_error','tool_error']:
    a=infra.episode(2*i);messages=copy.deepcopy(a['turns'][0]['request']['messages']);marker='\n\nYou have at most 20 assistant responses.'
    assert marker in messages[0]['content'];messages[0]['content']=messages[0]['content'].split(marker)[0]+INSTRUCTION
    data=BASE/'data'/a['task_id'];task=dict(index=i,task_id=a['task_id'],source=a['source'],messages=messages,ground_truth=dict(fit_path=str(data/'fit.npz'),reward_path=str(data/'reward.npz')))
    for attempt in range(3):
     calls=0
     async def execute(name,args,fit):
      nonlocal calls
      if name!='search_experience':return await execute_project_tool(name,args,fit)
      calls+=1
      if calls>2:return dict(valid=False,error='Search budget exhausted; continue with the data and equation tools.'),None
      q=args.get('query')
      if not isinstance(q,str) or not q.strip() or len(q)>2000:return dict(valid=False,error='Provide a nonempty English query of at most 2000 characters.'),None
      return await asyncio.to_thread(RETRIEVER.search,version,i,exclude,q),None
     start=time.monotonic();d=await run_episode(task,client,str(MODEL),schemas,dict(cfg,seed=a['sampling_seed'],_tokenizer=tok),folder,tool_executor=execute)
     d.update(group=group,wall_seconds=time.monotonic()-start);save(p,d)
     if d['finish_reason'] not in ['api_error','tool_error']:break
     save(RUN/group/'failed-attempts'/f'{i}-{attempt}.json',d)
    if d['finish_reason'] in ['api_error','tool_error']:raise RuntimeError(f'{group} {i} infrastructure failure')
   completed+=1;status(phase,group=group,completed=completed,total=len(indices));print(phase,group,i,completed,flush=True)
 try:await asyncio.gather(*(one(i) for i in indices))
 finally:await client.close()

if __name__=='__main__':
 RUN.mkdir(parents=True,exist_ok=True)
 with (RUN/'run.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  snapshot=RUN/'source-snapshot'
  if not snapshot.exists():shutil.copytree(BASE/'source-snapshot',snapshot)
  shutil.copy2(__file__,RUN/'pipeline.py');sys.path.insert(0,str(snapshot))
  save(RUN/'manifest.json',dict(groups=GROUPS,baseline=str(BASE),embedding_model=str(EMBED),embedding_usage='Official last-token pooling, L2 normalization, instructed query, title+retrieval_text documents, CPU float32',embedding_weights_sha256=digest(EMBED/'model.safetensors'),top_k=3,max_searches=2,tp=8,solver=str(MODEL),configuration=read(BASE/'manifest.json')['configuration'],tool_schema=SCHEMA,system_addition=INSTRUCTION,pilot=PILOT,pilot_gate='For each of four groups: at least 2/8 episodes voluntarily retrieve and subsequently execute a valid equation evaluation; no forced tool_choice or injected search; exclusion tests must pass.',interpretation='Same training corpus; excluded setting masks only the current task_id; same-expression tasks remain eligible. Frozen no-experience baseline is historical.',training_updates=0))
  server=None
  try:
   status('BUILDING_INDEX');RETRIEVER=Retrieval()
   status('WAITING_FOR_GPUS')
   while True:
    used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    if len(used.splitlines())==8 and all(int(x)<1024 for x in used.splitlines()):break
    time.sleep(30)
   server=infra.start(MODEL,'evaluation')
   gates=[]
   for group in GROUPS:
    asyncio.run(evaluate(group,PILOT,'PILOT'));s=summarize(group);gates.append(dict(group=group,passed=s['continued_with_valid_evaluation']>=2,**{k:s[k] for k in ['completed','retrieval_episodes','continued_with_valid_evaluation']}))
   save(RUN/'pilot-gate.json',dict(passed=all(g['passed'] for g in gates),groups=gates))
   if not all(g['passed'] for g in gates):raise RuntimeError('Autonomous retrieval pilot gate failed; full evaluation not started')
   for group in GROUPS:asyncio.run(evaluate(group,list(range(1024)),'EVALUATING'));summarize(group)
   summaries=[{k:v for k,v in summarize(g).items() if k!='rows'} for g in GROUPS]
   save(RUN/'comparison.json',dict(tasks_per_group=1024,baseline_mean_reward=sum(infra.episode(2*i)['terminal']['score'] for i in range(1024))/1024,groups=summaries));status('COMPLETED',groups=summaries)
  except Exception as e:status('FAILED',error=repr(e));raise
  finally:
   if server is not None:infra.stop(server)
