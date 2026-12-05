"""Run one official Transform method; never expose hidden observations to search."""
import argparse, json, os, random, sys, time, resource, traceback
from pathlib import Path

def write(path, obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,default=str)); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--method',choices=['lasr'],required=True); p.add_argument('--task',required=True)
    a=p.parse_args(); run=Path(a.run); out=run/a.method/a.task; out.mkdir(parents=True,exist_ok=True)
    start=time.time(); task=json.loads((run/'public-tasks'/f'{a.task}.json').read_text()); manifest=json.loads((run/'manifest.json').read_text())
    sys.path[:0]=[manifest['benchmark_source'],manifest['benchmark_source']+'/methods']
    import numpy as np
    random.seed(task['search_seed']); np.random.seed(task['search_seed'])
    from bench.dataclasses import SEDTask
    points=np.load(task['fit_path'])['points']
    native_task=SEDTask(a.task,['output']+task['input_names'],task['symbol_descs'],['O']+['V']*len(task['input_names']),points)
    write(out/'native-status.json',dict(phase='RUNNING',pid=os.getpid(),started_epoch=start,method=a.method,task_id=a.task))
    endpoint=f'http://localhost:{manifest["relay_port"]}/{a.method}/{a.task}/v1'
    try:
        if a.method=='llmsr':
            from llmsr import sampler,config,evaluator
            from methods.llmsr.searcher import LLMSRSearcher
            from openai import AsyncOpenAI
            class NativeCoder(sampler.LocalLLM):
                def __init__(self,n):
                    super().__init__(n,api_url=endpoint,api_key='local')
                    self.client=AsyncOpenAI(base_url=endpoint,api_key='local',max_retries=0,timeout=1200)
                async def _async_draw_single_sample_api(self,prompt,cfg,timeout=None):
                    # Original instruction, role, output length and body extraction.
                    response=await self.client.chat.completions.create(model=manifest['model'],messages=[dict(role='user',content='\n'.join([self._instruction_prompt,prompt]))],max_tokens=1024)
                    body=response.choices[0].message.content
                    return sampler._extract_body(body,cfg) if self._trim else body
            original_run=evaluator.LocalSandbox.run; terminal={}; fit_serial=0
            def audited_run(self,*args,**kwargs):
                nonlocal fit_serial
                t=time.time(); result=original_run(self,*args,**kwargs); fit_serial+=1
                with (out/'fit-events.jsonl').open('a') as f:
                    f.write(json.dumps(dict(index=fit_serial,function=args[1],started_epoch=t,finished_epoch=time.time(),success=bool(result[1]),result=result[0]),default=str)+'\n')
                if args[1]=='optimize' and result[1]: terminal['params']=result[0]
                return result
            evaluator.LocalSandbox.run=audited_run
            cfg=config.Config(use_api=True,api_model=manifest['model'])
            results=LLMSRSearcher('LLM-SR-Coder',cfg,NativeCoder,1000,str(out/'native')).discover(native_task)
            if 'params' not in terminal: raise RuntimeError('Native terminal BFGS did not export fitted parameters')
            final=dict(method='llmsr',task_id=a.task,input_names=task['input_names'],code=results[0].equation.program_format,params=terminal['params'],native_selection=results[0].aux)
        else:
            (out/'tmp').mkdir(exist_ok=True)
            from methods.lasr.searcher import LasrSearcher
            import pysr
            from native_client_budget import install as install_native_budget
            install_native_budget(run,a.task,out)
            # Freeze seed and bounded CPU parallelism; all native search settings retained.
            import functools
            orig_init=pysr.PySRRegressor.__init__
            @functools.wraps(orig_init)
            def configured_init(self,*args,**kwargs):
                expected=manifest['lasr']
                for key,value in [('niterations',25),('ncyclesperiteration',550),('populations',10),('population_size',33),('maxsize',30)]:
                    if kwargs.get(key)!=value: raise RuntimeError('Paper configuration mismatch: '+key)
                if kwargs['llm_options']['idea_threshold']!=20: raise RuntimeError('Paper active-concept threshold is not20')
                if any(kwargs['llm_options']['weights'][key]!=0.02 for key in ['llm_mutate','llm_crossover','llm_gen_random']): raise RuntimeError('Paper LLM operation weights are not0.02')
                write(out/'effective-paper-config.json',dict(niterations=25,ncyclesperiteration=550,populations=10,population_size=33,maxsize=30,llm_weights=kwargs['llm_options']['weights'],active_concept_threshold=kwargs['llm_options']['idea_threshold'],max_evals=kwargs.get('max_evals'),binary_operators=kwargs['binary_operators'],unary_operators=kwargs['unary_operators'],response_ceiling=1000,interpretation=expected['candidate_counting_note']))
                kwargs.update(random_state=task['search_seed'],procs=0,multithreading=False,deterministic=True,delete_tempfiles=False)
                return orig_init(self,*args,**kwargs)
            pysr.PySRRegressor.__init__=configured_init
            original_fit=pysr.PySRRegressor.fit
            @functools.wraps(original_fit)
            def audited_fit(self,*args,**kwargs):
                with (out/'gp-events.jsonl').open('a') as f:f.write(json.dumps(dict(phase='native_GP_STARTED',epoch=time.time()))+'\n')
                result=original_fit(self,*args,**kwargs)
                with (out/'gp-events.jsonl').open('a') as f:f.write(json.dumps(dict(phase='native_GP_FINISHED',epoch=time.time(),pareto_rows=len(self.equations_)))+'\n')
                return result
            pysr.PySRRegressor.fit=audited_fit
            searcher=LasrSearcher('LaSR-Qwen9B','local',manifest['model'],endpoint,manifest['lasr_source']+'/prompts/',str(out/'native'),str(out/'tmp'),num_iterations=25,num_populations=10,llm_weight=0.02,max_num_samples=2000)
            searcher.llm_options['idea_threshold']=20
            searcher.llm_options['http_kwargs'].update(retries=0,readtimeout=0)
            results=searcher.discover(native_task)
            import sympy
            expression=sympy.sympify(results[0].equation.expression)
            expression=expression.xreplace({sympy.Symbol('x'+str(i)):sympy.Symbol(n) for i,n in enumerate(task['input_names'])})
            final=dict(method='lasr',task_id=a.task,input_names=task['input_names'],expression=str(expression),parameter_map={},native_selection=results[0].aux)
        write(out/'final.json',final)
        phase='COMPLETED'
    except Exception as e:
        phase='FAILED'; write(out/'native-failure.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),budget_unfinished=True)); traceback.print_exc()
    usage=resource.getrusage(resource.RUSAGE_SELF); children=resource.getrusage(resource.RUSAGE_CHILDREN)
    write(out/'runtime.json',dict(phase=phase,task_id=a.task,method=a.method,pid=os.getpid(),started_epoch=start,finished_epoch=time.time(),wall_seconds=time.time()-start,cpu_seconds=usage.ru_utime+usage.ru_stime+children.ru_utime+children.ru_stime,max_rss_kb=usage.ru_maxrss))
    write(out/'native-status.json',dict(phase=phase,pid=os.getpid(),finished_epoch=time.time(),method=a.method,task_id=a.task))
    if phase!='COMPLETED': sys.exit(1)

if __name__=='__main__': main()
