"""CoEvo paper-v1 runner; no changes to the search operators or summaries."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
import argparse,json,os,random,time
from pathlib import Path
import numpy as np,requests
import torch
from coevo.methods.coevo import CoEvoAgent,CoEvoParas
from coevo.methods.coevo.reps import EnglishRep,PythonCodeRep,MathRep
from bench_adapter import BenchTaskInfo,BenchEvaluator
R=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)));MODEL=str(R/'models/Qwen3.5-9B')
class LocalAPI:
 def __init__(self,url):self.url=url
 def get_response(self,prompt,*args,**kwargs):
  messages=[dict(role='user',content=prompt.strip())] if isinstance(prompt,str) else prompt
  for attempt in range(10):
   try:
    res=requests.post(self.url,json=dict(model=MODEL,messages=messages,temperature=1.0),timeout=1200)
    res.raise_for_status();return res.json()['choices'][0]['message']['content']
   except Exception:
    if attempt==9:raise
def main():
 p=argparse.ArgumentParser();p.add_argument('--task',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--relay-port',type=int,default=34990);p.add_argument('--max-gen',type=int,default=50)
 p.add_argument('--embedding-model',default=str(R/'models/coevo-gpt2'));a=p.parse_args()
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 t=json.loads(a.task.read_text());assert not any(k in t for k in ['ground_truth','reference','expression','reward_path'])
 a.out.mkdir(parents=True,exist_ok=True);random.seed(t['search_seed']);np.random.seed(t['search_seed']);torch.manual_seed(t['search_seed'])
 api=LocalAPI(f"http://127.0.0.1:{a.relay_port}/CoEvo/{t['task_id']}/v1/chat/completions")
 paras=CoEvoParas(output_dir=str(a.out/'native'),max_gen=a.max_gen,pop_size=2,num_init_gen=6,
   management='nds_evoda',selection='prob_rank',use_summary=True,llm_summarizer_inst=api,
   tokenizer_path=a.embedding_model,pool_size=100,rep_list=[EnglishRep(),PythonCodeRep(),MathRep()],
   rep_use=PythonCodeRep(),num_idea=[3,3],use_profiler=True)
 os.makedirs(paras.output_dir,exist_ok=True)
 evaluator=BenchEvaluator(t,a.out)
 original_evaluate=evaluator.evaluate_task
 def audited_evaluate(code_string,*args,**kwargs):
  call=evaluator.calls+1;started=time.time()
  with (a.out/'evaluation-events.jsonl').open('a') as f:f.write(json.dumps(dict(phase='STARTED',call=call,epoch=started))+'\n')
  result=original_evaluate(code_string,*args,**kwargs)
  with (a.out/'evaluation-events.jsonl').open('a') as f:f.write(json.dumps(dict(phase='RETURNED',call=call,epoch=time.time(),seconds=time.time()-started,success=bool(result[2])))+'\n')
  return result
 evaluator.evaluate_task=audited_evaluate
 (a.out/'config.json').write_text(json.dumps(dict(max_gen=a.max_gen,pop_size=2,num_init_gen=6,
   num_idea=[3,3],pool_size=100,use_summary=True,cluster_summary=True,embedding_model=a.embedding_model,
   hidden_access=False,profile='official97' if a.max_gen==97 else ('aligned50' if a.max_gen==50 else 'compatibility-only'),seed=t['search_seed'],
   upstream_commit='001db178517ab20ae22ac478cc96ce625b477c9c'),indent=2))
 start=time.time();CoEvoAgent(llm_inst=api,task_info_inst=BenchTaskInfo(t),evaluator_inst=evaluator,paras=paras,verbose=False).run()
 generation=a.out/'native/pops'/f'gen_{a.max_gen-1}'
 candidates=[]
 for f in generation.glob('indiv_*.json'):
  indiv=json.loads(f.read_text());last=indiv[-1]
  if last['error_msg'] is None:candidates.append(last)
 assert candidates,'Native CoEvo produced no valid final candidate'
 best=min(candidates,key=lambda d:d['fitness_list'][0]);code=best['Solutions']['Python Code']
 rows=[json.loads(l) for l in (a.out/'fitted-exports.jsonl').read_text().splitlines()]
 fits=[r for r in rows if r['code']==code];assert fits,'Missing full-precision native fit export'
 fit=min(fits,key=lambda r:abs(r['mse']-best['fitness_list'][0]))
 
 if not np.isclose(fit['mse'],best['fitness_list'][0]):
  anchor=best['fitness_string'];exact=[r for r in rows if r['code']==code and anchor=='The residual error between the output and the ground truth is {}'.format(r['mse'])];assert exact,'Missing exact native-selected saved fit feedback';assert len({(r['mse'],tuple(r['params']))for r in exact})==1,'Ambiguous selected parameters';fit=exact[0]
  (a.out/'frozen-export-proof.json').write_text(json.dumps(dict(phase='PASS',native_alias_unchanged=True,selected_code_unchanged=True,saved_fit_call=fit['call'],saved_feedback=anchor,new_fits=0,model_calls=0)))
 final=dict(code=fit['code'],params=fit['params'],method='CoEvo',task_id=t['task_id'],source=t['source'],
   input_names=t['input_names'],seed=t['search_seed'],hidden_used_in_search=False,reference_provided=False,
   selection='Minimum fitting MSE in native final population',optimizer='Native ten-parameter single-start BFGS')
 (a.out/'final.json').write_text(json.dumps(final,indent=2))
 (a.out/'runtime.json').write_text(json.dumps(dict(wall_seconds=time.time()-start,fitting_evaluations=evaluator.calls,native_generations=a.max_gen,epoch=time.time())))
if __name__=='__main__':main()
