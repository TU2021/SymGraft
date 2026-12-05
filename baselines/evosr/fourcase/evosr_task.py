"""Run upstream EvoSR-LLM with public observations and auditable local serving."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[3]))
import argparse, ast, inspect, json, multiprocessing as mp, os, random, sys, textwrap, time
from pathlib import Path
import numpy as np

ROOT=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
class TransportFault(BaseException):pass
MODEL=str(ROOT/'models/Qwen3.5-9B')

def fit_worker(connection, dataset):
    from Problems.problems import ProblemSR
    p=ProblemSR('llm_srbench',dataset,None)
    while True:
        try:code=connection.recv()
        except EOFError:return
        start=time.perf_counter()
        try:
            mse,params=p.train_evaluate(code)
            connection.send(dict(mse=None if mse is None else float(mse),
                                 params=None if params is None else np.asarray(params).tolist(),
                                 seconds=time.perf_counter()-start))
        except Exception as error:
            connection.send(dict(mse=None,params=None,error=repr(error),seconds=time.perf_counter()-start))

class PersistentFit:
    def __init__(self,dataset,out):
        self.dataset,self.out=dataset,out;self.start()
    def start(self):
        parent,child=mp.get_context('fork').Pipe();self.connection=parent
        self.process=mp.get_context('fork').Process(target=fit_worker,args=(child,self.dataset),daemon=True)
        self.process.start();child.close()
    def close(self):
        if self.process.is_alive():self.process.terminate()
        self.process.join(timeout=2)
        if self.process.is_alive():self.process.kill();self.process.join()
        self.connection.close()
    def evaluate(self,code,fe):
        start=time.perf_counter();self.connection.send(code)
        if self.connection.poll(30):result=self.connection.recv()
        else:
            self.close();self.start();result=dict(mse=None,params=None,error='Native 30-second fitting deadline')
        result.update(code=code,fe=fe,wall_seconds=time.perf_counter()-start,epoch=time.time())
        with (self.out/'fit-events.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        return result['mse'],None if result['params'] is None else np.asarray(result['params'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--max-fe',type=int,default=1000)
    p.add_argument('--relay-port',type=int,default=34989);p.add_argument('--replay-state',type=Path);p.add_argument('--replay-only',action='store_true');a=p.parse_args()
    task=json.loads(a.task.read_text());os.environ['SR_SEARCH_SEED']=str(task['search_seed']);random.seed(task['search_seed']);np.random.seed(task['search_seed']);assert not any(k in task for k in ['ground_truth','reference','expression','reward_path'])
    out=a.out.resolve();assert not(out/'config.json').exists(),'Never restart sampled native tasks without strict replay';out.mkdir(parents=True,exist_ok=True);os.chdir(out)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'source-snapshot/upstream'))
    from durable_replay import Replay, ReplayReady
    replay=Replay(a.replay_state,out,a.replay_only) if a.replay_state else None
    original_sleep=time.sleep
    if replay:
        time.sleep=lambda seconds: None if not replay.live else original_sleep(seconds)
    import requests
    from llm.api_local_llm import InterfaceLocalLLM
    url=f'http://localhost:{a.relay_port}/EvoSR-LLM/{task["task_id"]}/v1/chat/completions'
    def local_response(self,prompt):
        if replay:
            cached=replay.response(prompt)
            if cached is not None:return cached
        try:
            with requests.Session() as client:
                client.trust_env=False
                response=client.post(url,json=dict(model=MODEL,messages=[dict(role='user',content=prompt)]),timeout=(30,None),headers={'Connection':'close'})
                response.raise_for_status();return response.json()['choices'][0]['message']['content']
        except Exception as error:raise TransportFault(repr(error)) from error
    InterfaceLocalLLM.get_response=local_response
    from Problems.prompts import GetPrompts
    names=task['input_names']
    example='import numpy as np\n\ndef equation('+', '.join(names+['params'])+'):\n    return params[0]*'+names[0]+' + params[1]\n'
    GetPrompts.parse_spec_file=lambda self:(task['background'],
        'Input variables: '+', '.join(names)+'. Each is a one-dimensional array.',
        'Return the predicted target y as a one-dimensional array.',example)
    points=np.load(task['fit_path'])['points'];rng=np.random.default_rng(task['seed']);ix=rng.permutation(len(points))
    cut=max(1,min(len(points)-1,int(.8*len(points))));tr,va=ix[:cut],ix[cut:]
    # Upstream logs ID/OOD every generation; both search-visible datasets are visible validation.
    visible=np.column_stack([points[:,1:],points[:,0]])
    dataset=dict(train_data=visible[tr],valid_data=visible[va],test_data=visible[va])
    from Problems.problems import ProblemSR
    # Replace complete local names, avoiding n corrupting the NumPy namespace.
    expansion=textwrap.dedent(inspect.getsource(ProblemSR.extract_expression))
    expansion=expansion.replace('expr.replace(var, f"({sub_expr[-1]})")',
        're.sub(r"\\b" + re.escape(var) + r"\\b", lambda _: f"({sub_expr[-1]})", expr)')
    scope=dict(ProblemSR.extract_expression.__globals__);exec(expansion,scope)
    ProblemSR.extract_expression=scope['extract_expression']
    problem=ProblemSR('llm_srbench',dataset,None);problem.problem_name=task['task_id']
    problem.var_name=names;problem.output_name=['y']
    sandbox=PersistentFit(dataset,out)
    def train_evaluate(code):
        problem.fe+=1
        if replay:
            cached=replay.fit(problem.fe)
            if cached is not None:return cached
        return sandbox.evaluate(code,problem.fe)
    problem.train_evaluate=train_evaluate
    if replay:
        original_complexity=problem.cal_equ_complexity
        problem.cal_equ_complexity=lambda code: replay.complexity(code,original_complexity)
    from utils.util import Paras
    from algorithm.sr_evol import SrEvol
    settings=dict(pop_size=10,offspring_size=2,max_fe=a.max_fe,operators_gen_num=120,n_process=4,
                  lamda=1e-5,alpha=5.0,eva_timeout=30,eva_numba_decorator=False,
                  llm_use_local=True,llm_local_url=url,llm_model=MODEL,exp_output_path=str(out/'native'))
    (out/'native').mkdir(exist_ok=True)
    cfg=Paras();cfg.set_paras(**settings)
    (out/'config.json').write_text(json.dumps(dict(settings=settings,upstream_commit='0e4d95e7cd456784de57c3ca61be3d6399f08678',
        hidden_access=False,changes=['OpenAI-compatible local transport','Public observation/task adapter',
        'Search ID/OOD logs use visible validation','Persistent process enforces existing 30-second timeout',
        'Whole-name expansion fixes n corrupting np.exp'],
        upstream_python_seed=task['search_seed']),indent=2))
    (out/'split.json').write_text(json.dumps(dict(training_indices=tr.tolist(),validation_indices=va.tolist())))
    start=time.time()
    try:
        SrEvol(cfg,problem).run()
        candidates=[json.loads(f.read_text()) for f in (out/'native/pops_best').glob('*.json')]
        best_native=json.loads((out/'native/best_equ.json').read_text())
        code=best_native.get('param_code')
        assert isinstance(code,str) and 'def equation' in code, 'Missing frozen native best function'
        # The common scorer passes an unused parameter vector to frozen functions.
        tree=ast.parse(code)
        function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='equation')
        if 'params' not in [arg.arg for arg in function.args.args]:
            function.args.args.append(ast.arg(arg='params'));function.args.defaults.append(ast.Constant(None))
        code=ast.unparse(tree)
        final=dict(code=code,params=[],selection='Native complexity-regularized fitting objective',
                   optimizer='Native single-start BFGS',native_parameter_rounding=5)
        final.update(method='EvoSR-LLM',task_id=task['task_id'],source=task['source'],
                     input_names=names,seed=task['seed'],reference_provided=False,
                     hidden_used_in_search=False,profile='aligned1000' if a.max_fe==1000 else 'compat-pilot')
        (out/'final.json').write_text(json.dumps(final,indent=2))
        (out/'runtime.json').write_text(json.dumps(dict(wall_seconds=time.time()-start,
            fitting_evaluations=problem.fe,native_budget=a.max_fe,epoch=time.time())))
    except ReplayReady:
        replay.record('VERIFIED_REPLAY_ONLY')
    finally:
        time.sleep=original_sleep
        sandbox.close()
        import resource
        own=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
        (out/'process-cost.json').write_text(json.dumps(dict(wall_seconds=time.time()-start,process_cpu_seconds=own.ru_utime+own.ru_stime,finished_children_cpu_seconds=children.ru_utime+children.ru_stime,process_peak_rss_kib=own.ru_maxrss,finished_epoch=time.time())))

if __name__=='__main__':main()
