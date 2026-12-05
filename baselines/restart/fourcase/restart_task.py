"""Invoke five released search methods on public observations, without references.

Profiles separate development checks from full, native-budget benchmark runs.
The hidden observations are unavailable to this process.
"""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
import argparse,importlib,json,os,re,sys,time,resource,hashlib
from functools import partial
from pathlib import Path
import numpy as np
MODEL=('@SYMGRAFT_RUNTIME_ROOT@/models/Qwen3.5-9B'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT))

def main():
 p=argparse.ArgumentParser();p.add_argument('--method',choices=['RESTART'],required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--task',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--profile',choices=['compat-pilot','full'],default='compat-pilot');p.add_argument('--relay-port',type=int,default=34884);a=p.parse_args();full=a.profile=='full'
 t=json.loads(a.task.read_text());search_seed=t.get('search_seed',t['seed']);import random;random.seed(search_seed);np.random.seed(search_seed);os.environ['SR_SEARCH_SEED']=str(search_seed);assert not any(k in t for k in ['ground_truth','reward_path','reference','expression'])
 out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);os.chdir(out)
 (out/'native-adapter-source.py').write_bytes(Path(__file__).read_bytes())
 (out/'source-hash.json').write_text(json.dumps(dict(native_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
 os.environ['SR_BASELINE_COST_DIR']=str(out)
 os.environ['PYTHONPATH']=str(a.root/'adapters/cost-hooks')+os.pathsep+str(a.root/'adapters')+os.pathsep+os.environ.get('PYTHONPATH','')
 import native_cost_context
 native_cost_context.activate()
 from durable_transport import install as install_transport
 install_transport(out)
 (out/'cost-context.json').write_text(json.dumps(dict(task_id=t['task_id'],method=a.method,start_epoch=time.time(),pid=os.getpid(),paid_api=False,reference_provided=False),indent=2))
 data=np.load(t['fit_path'])['points'];names=t['input_names'];x=data[:,1:];y=data[:,0]
 assert len(names)==x.shape[1]
 rng=np.random.default_rng(t['seed']);idx=rng.permutation(len(y));cut=max(1,min(len(y)-1,int(len(y)*0.8)));tr,va=idx[:cut],idx[cut:]
 (out/'split.json').write_text(json.dumps(dict(training_indices=tr.tolist(),validation_indices=va.tolist(),hidden_access=False)))
 m=a.method;repo=a.root/'repos'/m;sys.path.insert(0,str(repo));url=f"http://localhost:{a.relay_port}/{m}/{t['task_id']}/v1"
 comp=dict(mode='openai',model=MODEL,base_url=url,api_key='local-relay',max_tokens=4096,temperature=0.7)
 (out/'public-task.json').write_text(json.dumps(t,indent=2));native={};final={}
 if m=='RESTART':
  import torch
  torch.manual_seed(search_seed);torch.cuda.manual_seed_all(search_seed)
  if os.environ.get('SR_RESTART_REQUIRE_CUDA')=='1':
   assert torch.cuda.is_available(), 'RESTART E2E requires CUDA; CPU fallback is forbidden'
  from runtime_optimizations import install_restart
  install_restart()
  from methods.RESTART import pipeline,config,sampler,evaluator,profile
  from methods.RESTART.searcher import eval_spec
  weights=Path(('@SYMGRAFT_RUNTIME_ROOT@/models/e2e/model1.pt'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
  if not (out/'e2e.pt').exists():(out/'e2e.pt').symlink_to(weights)
  header='def equation('+', '.join(f'{n}: np.ndarray' for n in names)+', params: np.ndarray) -> np.ndarray:'
  body=' + '.join(f'params[{i}]*{n}' for i,n in enumerate(names))+f' + params[{len(names)}]'
  spec='"""'+t['background'].replace('"""','')+'"""\n'+eval_spec+'\n@equation.evolve\n'+header+'\n    """Predict observations; numeric parameters are fitted."""\n    return '+body+'\n'
  import yaml,dataclasses
  official=yaml.safe_load((repo/'configs/RESTART_qwen3_8b.yaml').read_text())
  cfg=config.Config(experience_buffer=config.ExperienceBufferConfig(num_islands=(official['num_islands'] if full else 2),reset_period=official['reset_period'],num_concepts_in_prompt_header=official['num_concepts_in_prompt_header']),num_evaluators=1,num_samplers=1,samples_per_prompt=(official['samples_per_prompt'] if full else 1),evaluate_timeout_seconds=30,use_api=True,api_model=MODEL,api_url=url,api_key='local-relay',residual_config=official['residual_config'],concept_llm=official['concept_llm'],init=config.InitConfig(**official['init']))
  (out/'config.json').write_text(json.dumps(dict(effective=dataclasses.asdict(cfg),global_max_sample_num=(1000 if full else 4),origin='configs/RESTART_qwen3_8b.yaml; original max samples1000',num_evaluators_note='Official searcher does not forward YAML num_evaluators; effective native default is1'),indent=2))
  old=profile.Profiler.register_function
  def exported(self,fun,*pos,**kw):
   old(self,fun,*pos,**kw)
   v=getattr(fun,'params',None);score=getattr(fun,'score',None)
   if v is not None and score is not None:
    with (out/'fitted-exports.jsonl').open('a') as f:f.write(json.dumps(dict(code=str(fun),params=np.asarray(v).tolist(),score=float(score)))+'\n')
  profile.Profiler.register_function=exported
  sampler.Sampler._global_samples_nums=1
  native=pipeline.main(specification=spec,inputs={'data':{'inputs':list(x.T),'outputs':y}},config=cfg,max_sample_nums=(1000 if full else 4),class_config=config.ClassConfig(llm_class=partial(sampler.LocalLLM,api_url=url,api_key='local-relay',thinking_enabled=official['thinking_enabled']),sandbox_class=evaluator.LocalSandbox),log_dir=str(out/'native'))
  rows=[json.loads(s) for s in (out/'fitted-exports.jsonl').read_text().splitlines()]
  best=max(rows,key=lambda s:s['score']);assert np.isclose(best['score'],native._cur_best_program_score)
  final=dict(code=best['code'],params=best['params'],selection='native maximum visible fit score; fitted parameters exported without refitting',optimizer='native BFGS with E2E initialization');native=dict(best_score=native._cur_best_program_score,best_program=native._cur_best_program_str)
 (out/'native-result.json').write_text(json.dumps(native,default=str,indent=2))
 final.update(method=m,task_id=t['task_id'],source=t['source'],input_names=names,seed=search_seed,profile=a.profile,reference_provided=False,hidden_used_in_search=False)
 assert final.get('expression') or final.get('code'),'No final expression'
 (out/'final.json').write_text(json.dumps(final,default=str,indent=2));print(json.dumps(dict(method=m,task_id=t['task_id'],final_saved=True)))
if __name__=='__main__':
 start=time.time()
 try:main()
 finally:
  folder=os.environ.get('SR_BASELINE_COST_DIR')
  if folder:
   own=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
   (Path(folder)/'process-cost.json').write_text(json.dumps(dict(wall_seconds=time.time()-start,process_cpu_seconds=own.ru_utime+own.ru_stime,finished_children_cpu_seconds=children.ru_utime+children.ru_stime,process_peak_rss_kib=own.ru_maxrss,children_peak_rss_kib=children.ru_maxrss,finished_epoch=time.time()),indent=2))
