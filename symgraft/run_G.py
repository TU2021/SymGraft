"""G-feature pilot, automatic mechanism gate, and full frozen-Coder Synth129 search."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[1]))
import asyncio,copy,datetime,fcntl,hashlib,json,multiprocessing,os,shutil,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
RUN=Path(os.environ['GR_RUN'])
GROUP=os.environ.get('GR_GROUP','GR-effective')
BRANCH=GROUP=='GR-full'
BASE=ROOT/'runs/llmsrbench-mixed-search-A-g0001-20261005'
MODEL=str(ROOT/'models/Qwen3-Coder-30B-A3B-Instruct')
# multiprocessing restores the parent's sys.path; keep the isolated CPU worker dependencies.
if str(ROOT/'envs/g-feature/bin') in sys.executable:
    sys.path.insert(0,str(ROOT/'envs/g-feature'/f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'))
os.environ.update(SR_SEARCH_RUN=str(RUN),SR_SEARCH_GROUP='A',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    JULIA_DEPOT_PATH=str(ROOT/'envs/g-feature-julia'),PYTHON_JULIACALL_THREADS='1')
sys.path.insert(0,str(RUN/'source-snapshot'))
import original_A as baseline
from notebook_fleet import start_fleet,stop_fleet,ClientPool
from features import update_bank,resolve,digest
from prompt import SYSTEM,parse_proposal
from compose_effective import compose
from controller import fresh_next,update as update_stagnation,best_mse
save,read=baseline.save,baseline.read
FIT_SEM=None


def status(phase,**kw):
    save(RUN/'status.json',dict(phase=phase,pid=os.getpid(),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw))


def no_score(candidates,truth):return dict(valid=False,score=0.,reason='Deferred hidden scoring')


def public_events(record):
    events=[]
    for h in record.get('tool_history',[]):
        r=h.get('result',{})
        events.append(dict(tool=h['tool'],arguments=h.get('arguments'),valid=r.get('valid'),
            fit=r.get('fit'),params=r.get('params'),output=str(r.get('output',''))[:1500],error=r.get('error')))
    return events[-12:]


def clip_input(payload,tokenizer,maximum=26000):
    value=json.dumps(payload)
    if len(tokenizer.encode(value))<=maximum:return value
    # Clip only analyzer/code excerpts; explicitly mark them, never alter numeric reports.
    for e in payload['previous_visible_events']:
        e['output']=str(e.get('output',''))[:500]
        if isinstance(e.get('arguments'),dict):
            e['arguments']={k:(v[:800]+' [EXCERPTED]' if isinstance(v,str) and len(v)>800 else v) for k,v in e['arguments'].items()}
    value=json.dumps(payload)
    if len(tokenizer.encode(value))>maximum:raise ValueError('Feature proposal input too large')
    return value


async def propose(task,bank,pool,tokenizer,folder,outer,previous,names):
    path=folder/'feature-proposal.json'
    if path.exists():return read(path)
    # No task ground_truth object, reward fields, test predictions or reference formulas.
    payload=dict(problem=task['messages'][1]['content'],input_names=names,
        current_features=[dict(expression=f['expression'],initial_parameters=f['initial_parameters']) for f in bank[-32:]],
        candidates=[{k:c.get(k) for k in ['code','params','mse','mape']} for c in sorted(previous.get('pool',[]),key=lambda c:c['mse'])[:3]],
        previous_visible_events=public_events(previous['record']))
    messages=[dict(role='system',content=SYSTEM),dict(role='user',content=clip_input(payload,tokenizer))]
    save(folder/'feature-proposal-messages.json',messages)
    for attempt in range(3):
        async with pool.lease() as client:
            try:
                response=await client.chat.completions.create(model=MODEL,messages=messages,max_tokens=2048,
                    temperature=baseline.CONFIG['temperature'],top_p=baseline.CONFIG['top_p'],
                    seed=(task['seed']+outer*1000003)%2**31,
                    extra_body=dict(top_k=-1,min_p=0.,repetition_penalty=1.),timeout=1200)
            except Exception as e:
                save(folder/f'proposal-api-error-{attempt}.json',dict(error=repr(e)))
                if attempt==2:raise
                continue
        raw=response.model_dump();save(folder/'feature-proposal-response.json',raw)
        usage=response.usage.model_dump() if response.usage else {}
        try:features,rejected=parse_proposal(response.choices[0].message.content or '',names,task['task_id'],outer)
        except (ValueError,KeyError,TypeError,json.JSONDecodeError) as e:
            features=[];rejected=[dict(error=repr(e))]
        result=dict(features=features,rejected=rejected,usage=usage,assistant_responses=1,
                    parse_failure_policy='Consume the reserved response without an extra repair call')
        save(path,result);return result


async def solver(task,clients,tokenizer,folder,remaining_tokens,seed,max_turns=24):
    path=folder/'solver-complete.json'
    if path.exists():return read(path)
    from s1sr.aligned_inference import run_episode
    async with clients.lease() as client:
        for attempt in range(3):
            work=folder/f'solver-attempt-{attempt}';work.mkdir(parents=True,exist_ok=True)
            async def execute(name,args,fit):
                async with FIT_SEM:
                    result,candidate=await baseline.mixed_tool(name,args,fit,work)
                if candidate is not None:candidate=dict(candidate,mape=result.get('fit',{}).get('mape'))
                return result,candidate
            record=await run_episode(task,client,MODEL,read(RUN/'tools.json'),
                dict(baseline.CONFIG,max_assistant_turns=max_turns,trajectory_token_budget=remaining_tokens,
                    max_completion_tokens=remaining_tokens,seed=seed,_tokenizer=tokenizer),
                work,tool_executor=execute,scorer=no_score)
            if record['finish_reason'] not in ['api_error','tool_error']:
                save(path,record);return record
            save(work/'failure.json',record)
    raise RuntimeError('Persistent solver API/tool failure')


async def fit_compositions(result,task,folder,outer):
    out=folder/'composition-evaluations.json'
    if out.exists():return read(out)
    additions=[];audit=[]
    # Serialize the fits for one task; bound concurrency across tasks.
    for i,item in enumerate(result['candidates']):
        async with FIT_SEM:
            r,d=await asyncio.to_thread(baseline.mixed_execute,dict(mode='fit',code=item['code'],
                fit_points=__import__('numpy').load(task['ground_truth']['fit_path'])['points'].tolist()),folder,f'composition-{i}')
        entry=dict(**item,valid=r.get('valid'),fit=r.get('fit'),params=r.get('params'),error=r.get('error'),diagnostics=d)
        audit.append(entry)
        if r.get('valid'):
            additions.append(dict(code=item['code'],valid=True,params=r['params'],mse=r['fit']['mse'],mape=r['fit']['mape'],
                outer_round=outer,origin='G-feature-'+item['route'],feature_ids=item['feature_ids']))
    value=dict(candidates=additions,audit=audit);save(out,value);return value


async def evaluate(tasks,clients,tokenizer,workers,horizon):
    sem=asyncio.Semaphore(16)
    async def one(original):
        home=RUN/'synth'/GROUP/original['task_id'];home.mkdir(parents=True,exist_ok=True)
        state=dict(round=0,target=.001,stopped=False,pool=[],bank=[],stagnation=0,totals=dict(completion_tokens=0,prompt_tokens=0,
            tool_calls=0,wall_seconds=0.,feature_proposal_calls=0,numerical_compositions=0,cpu_search_seconds=0.))
        for outer in range(1,horizon+1):
            if state['stopped']:break
            folder=home/f'round-{outer:02d}';folder.mkdir(parents=True,exist_ok=True)
            summary=folder/'summary.json'
            if outer==1 and not summary.exists():
                src=BASE/'synth/A'/original['task_id']/'round-01'
                for name in ['summary.json','solver-complete.json']:shutil.copy2(src/name,folder/name)
                save(folder/'common-first-provenance.json',dict(source=str(src),
                    summary_sha256=hashlib.sha256(summary.read_bytes()).hexdigest()))
            if summary.exists():
                r=read(summary);before=best_mse(state['pool']);merged=baseline.merge_pool(state['pool'],r['new_candidates'])
                names,_=resolve(merged[0]['code'],__import__('numpy').load(original['ground_truth']['fit_path'])['points'].shape[1]-1) if merged else ([],None)
                bank=read(folder/'feature-bank.json') if (folder/'feature-bank.json').exists() else []
                if outer==1 and names:
                    bank,rejections=update_bank([],merged,names,len(names));save(folder/'feature-bank.json',bank)
                totals=dict(state['totals']);totals.update({k:r['totals'][k] for k in totals if k in r['totals']})
                stagnation=update_stagnation(state['stagnation'],before,best_mse(merged),r.get('fresh_exploration',False),first=outer==1)
                state=dict(round=outer,target=r['next_target'],stopped=r['stopped'],pool=merged,bank=bank,totals=totals,stagnation=stagnation)
                save(home/'state.json',state);continue
            async with sem:
                start=time.monotonic()
                import numpy as np
                n_inputs=np.load(original['ground_truth']['fit_path'])['points'].shape[1]-1
                if not state['pool']:raise RuntimeError('No A candidate to establish variable signature')
                names,_=resolve(state['pool'][0]['code'],n_inputs)
                previous_record=read(home/f'round-{outer-1:02d}'/'solver-complete.json')
                fresh=fresh_next(BRANCH,state['stagnation'])
                if fresh:
                    proposal=dict(features=[],rejected=[],usage={},assistant_responses=0,reason='Independent exploration replaces composition episode')
                    save(folder/'feature-proposal.json',proposal)
                else:
                    proposal=await propose(original,state['bank'],clients,tokenizer,folder,outer,
                        dict(pool=state['pool'],record=previous_record),names)
                bank={f['id']:f for f in state['bank']}
                for f in proposal['features']:bank.setdefault(f['id'],f)
                bank=list(bank.values())
                search_path=folder/'composition-search.json'
                if fresh:
                    search=dict(candidates=[],active_features=[],seconds=0.,pysr_executed=False,
                        rejected_exports=[],reason='Fresh exploration without inherited equations or features')
                    save(search_path,search)
                elif search_path.exists():search=read(search_path)
                else:
                    search=await asyncio.get_running_loop().run_in_executor(workers,compose,bank,
                        original['ground_truth']['fit_path'],names,str(folder),
                        (original['seed']+outer*1000003)%2**31,True,None,min(state['pool'],key=lambda c:c['mse']))
                    save(search_path,search)
                fits=await fit_compositions(search,original,folder,outer)
                initial_pool=baseline.merge_pool(state['pool'],fits['candidates'])
                task,chosen=baseline.prompt(original,state['target'],[] if fresh else initial_pool)
                active=set(search.get('active_features',[]))
                lines=[f['expression']+'; internal initial parameters '+json.dumps(f['initial_parameters']) for f in bank if f['id'] in active]
                if not fresh:
                    task['messages'][1]['content']+='\n\n--- Executable Features from Previous Search ---\n'+ '\n'.join(lines)+'\nThese are optional candidate building blocks. Internal parameters remain tunable. Use actual evaluations to decide which combinations are useful.\n'
                save(folder/'episode-mode.json',dict(fresh_exploration=fresh,stagnation_before=state['stagnation'],
                    incumbent_visible_mse=best_mse(state['pool']),max_turns=25 if fresh else 24,
                    inherited_prompt_candidates=len(chosen),active_features=len(lines)))
                spent=proposal['usage'].get('completion_tokens',0)
                remaining=16384-spent
                record=await solver(task,clients,tokenizer,folder,remaining,
                    (original['seed']+(outer-1)*1000003)%2**31,25 if fresh else 24)
                additions=fits['candidates']+[dict(c,outer_round=outer) for c in record['candidates']]
                merged=baseline.merge_pool(state['pool'],additions)
                bank,rejected=update_bank(bank,additions,names,n_inputs)
                for c in fits['candidates']:
                    gain=max(0.,(best_mse(state['pool'])-c['mse'])/max(abs(best_mse(state['pool'])),1e-300))
                    for f in bank:
                        if f['id'] in c.get('feature_ids',[]):
                            f['last_combined_round']=outer;f['best_visible_relative_gain']=max(f.get('best_visible_relative_gain',0.),gain)
                save(folder/'feature-bank.json',bank);save(folder/'extraction-rejections.json',rejected)
                async with FIT_SEM:terminal=await asyncio.to_thread(baseline.refit_terminal,merged,original,folder)
                target,stopped=baseline.next_target(state['target'],additions)
                totals=dict(state['totals'])
                totals['completion_tokens']+=record.get('total_completion_tokens',0)+spent
                totals['prompt_tokens']+=sum(t['response'].get('usage',{}).get('prompt_tokens',0) for t in record['turns'])+proposal['usage'].get('prompt_tokens',0)
                totals['tool_calls']+=len(record['tool_history']);totals['wall_seconds']+=time.monotonic()-start
                totals['feature_proposal_calls']+=proposal['assistant_responses'];totals['numerical_compositions']+=len(fits['candidates'])
                totals['cpu_search_seconds']+=search['seconds']
                assert len(record['turns'])+proposal['assistant_responses']<=25
                assert record.get('total_completion_tokens',0)+spent<=16384
                result=dict(task_id=original['task_id'],source=original['source'],group=GROUP,outer_round=outer,
                    next_target=target,stopped=stopped,terminal=terminal,new_candidates=additions,memory_candidates=chosen,totals=totals,
                    inner_turns=len(record['turns']),feature_proposal_responses=proposal['assistant_responses'],finish_reason=record['finish_reason'],fresh_exploration=fresh,
                    combined_completion_tokens=record.get('total_completion_tokens',0)+spent,
                    bank_size=len(bank),pysr_executed=search['pysr_executed'],composition_count=len(fits['candidates']))
                save(summary,result)
                stagnation=update_stagnation(state['stagnation'],best_mse(state['pool']),best_mse(merged),fresh)
                state=dict(round=outer,target=target,stopped=stopped,pool=merged,bank=bank,totals=totals,stagnation=stagnation)
                save(home/'state.json',state)
                status('EVALUATING',horizon=horizon,task_id=original['task_id'],outer_round=outer,reward=terminal['score'])
                print(json.dumps({k:result[k] for k in ['task_id','outer_round','bank_size','composition_count','inner_turns']}),flush=True)
    await asyncio.gather(*(one(t) for t in tasks))


def summarize(tasks,horizon):
    rows=[]
    for task in tasks:
        home=RUN/'synth'/GROUP/task['task_id'];s=read(home/'state.json')
        assert s['round']>=horizon or s['stopped']
        rows.append(read(home/f'round-{min(s["round"],horizon):02d}'/'summary.json'))
    current=dict(completed=len(rows),expected=len(tasks),mean_reward=sum(r['terminal']['score'] for r in rows)/len(rows),
        acc_counts={k:sum(r['terminal'].get('metrics',{}).get('acc_'+k,0) for r in rows) for k in ['0.1','0.01','0.001']},
        totals={k:sum(r['totals'].get(k,0) for r in rows) for k in ['completion_tokens','prompt_tokens','feature_proposal_calls','numerical_compositions','cpu_search_seconds','wall_seconds']},rows=rows)
    old=read(BASE/'comparisons'/f'synth-round-{horizon:02d}.json')['A']
    assert old['completed']==129 and len(tasks)==129
    save(RUN/'comparisons'/f'synth-round-{horizon:02d}.json',dict(A=old,**{GROUP:current},delta_reward=current['mean_reward']-old['mean_reward']))


async def work(clients,tokenizer,workers):
    if BRANCH and not (RUN/'fresh-development-approved.json').exists():
        task=read(RUN/'development-task.json')
        fresh_task,_=baseline.prompt(task,.001,[])
        assert 'Previously Explored Equations' not in fresh_task['messages'][1]['content']
        assert 'Executable Features' not in fresh_task['messages'][1]['content']
        folder=RUN/'fresh-development-probe';folder.mkdir(exist_ok=True)
        save(folder/'actual-input.json',fresh_task['messages'])
        rec=await solver(fresh_task,clients,tokenizer,folder,16384,task['seed'],25)
        assert any(t['tool']=='equation_evaluator' and t['result'].get('valid') for t in rec['tool_history'])
        save(RUN/'fresh-development-approved.json',dict(task_id=task['task_id'],tool_calls=len(rec['tool_history']),turns=len(rec['turns']),input_isolated=True))
    tasks=read(RUN/'tasks-synth.json');pilot=[tasks[i] for i in [0,1,3,4]]
    if not (RUN/'pilot-approved.json').exists():
        status('PILOT',tasks=4,outer_rounds=2)
        await evaluate(pilot,clients,tokenizer,workers,2)
        checks=[]
        for t in pilot:
            home=RUN/'synth'/GROUP/t['task_id']
            assert (home/'round-01/summary.json').read_bytes()==(BASE/'synth/A'/t['task_id']/'round-01/summary.json').read_bytes()
            if not (home/'round-02/summary.json').exists():continue
            f=home/'round-02';r=read(f/'summary.json');rec=read(f/'solver-complete.json');search=read(f/'composition-search.json')
            assert len(rec['turns'])+1<=25 and r['combined_completion_tokens']<=16384
            assert search['pysr_executed'] and rec['tool_history']
            assert any(h['tool']=='equation_evaluator' and h['result'].get('valid') for h in rec['tool_history'])
            assert r['composition_count']>0 and len(read(f/'feature-bank.json'))>0
            assert all(c['parameter_count']<=10 for c in search['candidates'])
            assert not any(e['route']=='sparse' and 'parameter' in e['reason'] for e in search.get('rejected_exports',[]))
            assert search.get('selection_audit')
            assert all(c['code'] in {x['code'] for x in read(home/'state.json')['pool']} for c in read(home/'round-01/summary.json')['new_candidates'] if c['valid'])
            text=json.dumps(read(f/'feature-proposal-messages.json'))
            assert 'reward_path' not in text and 'ground_truth' not in text
            checks.append(dict(task_id=t['task_id'],turns=len(rec['turns']),proposal_responses=1,
                composition_count=r['composition_count'],bank_size=r['bank_size'],pysr_executed=True))
        assert checks,'Gate needs actual new valid tool-executing trajectories'
        save(RUN/'pilot-approved.json',dict(checks=checks,first_episode_identical=True,
            gate='Execution, parameterized export, bank/pool inheritance and budget; never hidden performance'))
        status('FULL_RELEASED',tasks=129)
    for horizon in [1,5,10,20,40]:
        await evaluate(tasks,clients,tokenizer,workers,horizon);summarize(tasks,horizon)
    save(RUN/'full-complete.json',dict(tasks=129,max_outer_rounds=40))


def main():
    global FIT_SEM
    from transformers import AutoTokenizer
    multiprocessing.set_executable(str(ROOT/'envs/g-feature/bin/python'))
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        status('STARTING_FLEET');engines=start_fleet(RUN,ROOT,save)
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as workers:
            async def run():
                global FIT_SEM
                FIT_SEM=asyncio.Semaphore(4);clients=ClientPool()
                try:await work(clients,tokenizer,workers)
                finally:await clients.close()
            try:asyncio.run(run())
            finally:stop_fleet(engines)
        status('COMPLETE',tasks=129)
if __name__=='__main__':
    try:main()
    except Exception as e:status('FAILED',error=repr(e));raise
