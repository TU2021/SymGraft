"""G-feature pilot, automatic mechanism gate, and full frozen-Coder Synth129 search."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[2]))
import asyncio,copy,datetime,fcntl,hashlib,json,multiprocessing,os,shutil,sys,time
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
ROOT=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
RUN=Path(os.environ['GR_RUN'])
GROUP=os.environ.get('GR_GROUP','GR-effective')
BRANCH=True
VARIANT=os.environ['GR_VARIANT']
STAGE=os.environ.get('GR_STAGE','full')
assert VARIANT in ['control','prune','shape']
BASE=Path(os.environ.get('GR_FIRST_BASE',str(ROOT/'runs/llmsrbench-mixed-search-A-g0001-20261005')))
MODEL=os.environ.get('SYMGRAFT_BASE_MODEL',str(ROOT/'models/Qwen3-Coder-30B-A3B-Instruct'))
PROPOSER_MODEL=os.environ.get('SYMGRAFT_PROPOSER_MODEL',MODEL)
# multiprocessing restores the parent's sys.path; keep the isolated CPU worker dependencies.
if str(ROOT/'envs/g-feature/bin') in sys.executable:
    sys.path.insert(0,str(ROOT/'envs/g-feature'/f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'))
os.environ.update(SR_SEARCH_RUN=str(RUN),SR_SEARCH_GROUP='A',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    JULIA_DEPOT_PATH=str(ROOT/'envs/g-feature-julia'),PYTHON_JULIACALL_THREADS='1')
# Resource-only: lock original Julia dependency graph and prohibit network resolver.
os.environ.update(json.loads(Path(os.environ['FROZEN_JULIA_ENV_FILE']).read_text()))
sys.path.insert(0,str(RUN/'source-snapshot'))
from prune import prune_one,select_visible,prompt_view
from shape_profile import profile_bank
import original_A as baseline
from notebook_fleet import start_fleet,stop_fleet,ClientPool
from features import update_bank,resolve,digest
from prompt import SYSTEM,parse_proposal
from compose_effective import compose as original_compose

def compose(bank,fit_path,names,folder,seed,use_pysr=True,policy=None,best=None):
    if VARIANT!='shape':return original_compose(bank,fit_path,names,folder,seed,use_pysr,policy,best)
    import numpy as np
    outer=int(Path(folder).name.split('-')[-1])
    profiled,audit=profile_bank(bank,np.load(fit_path)['points'],best,seed,outer)
    Path(folder,'shape-screen-audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    ordered=sorted(profiled,key=lambda f:not any(s.get('kind')=='shape_profile' and s.get('outer_round')==outer for s in f['sources']))
    result=original_compose(ordered,fit_path,names,folder,seed,use_pysr,policy,best)
    result['profiled_bank']=profiled;result['shape_profile']=audit
    result['seconds']+=audit['seconds']
    return result
ARM=os.environ['ABLATION_ARM']
assert ARM=='FULL'
from controller import fresh_next,update as update_stagnation,best_mse
from native_budget import validate_folder
from recovery_support import task_home,faults,fault_path,authorize_task_once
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
    for attempt in range(1):
        async with pool.lease() as client:
            try:
                response=await client.chat.completions.create(model=PROPOSER_MODEL,messages=messages,max_tokens=2048,
                    temperature=baseline.CONFIG['temperature'],top_p=baseline.CONFIG['top_p'],
                    seed=(task['seed']+outer*1000003)%2**31,
                    extra_body=dict(top_k=-1,min_p=0.,repetition_penalty=1.),timeout=1200)
            except Exception as e:
                save(folder/f'proposal-api-error-{attempt}.json',dict(error=repr(e)))
                if attempt==0:raise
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
        for attempt in range(1):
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


async def prune_phase(pool,task,folder,outer,phase):
    path=folder/(phase+'-prune.json')
    if path.exists():return read(path)
    import numpy as np
    points=np.load(task['ground_truth']['fit_path'])['points']
    parent=select_visible(pool,points)
    if parent is None:return dict(children=[],audit=[],full_fits=0,seconds=0.)
    def fit(code,label):
        return baseline.mixed_execute(dict(mode='fit',code=code,fit_points=points.tolist()),folder,label)
    async with FIT_SEM:
        result=await asyncio.to_thread(prune_one,parent,points,fit,outer,phase)
    save(path,result);return result


async def terminal_result(pool,task,folder):
    # Persist the unchanged native terminal routine's return before later bookkeeping.
    path=folder/'native-terminal-result.json'
    if path.exists():return read(path)
    async with FIT_SEM:
        result=await asyncio.to_thread(baseline.refit_terminal,pool,task,folder)
    save(path,result)
    return result

async def evaluate(tasks,clients,tokenizer,workers,horizon):
    sem=asyncio.Semaphore(int(os.environ.get('GR_CONCURRENCY','64')))
    active={}
    @asynccontextmanager
    async def rolling_slot(original,outer):
        # A single verified driver owns this host's64 slots; semaphore below is authoritative.
        # Dedicated step60 evaluation; never scan historical scientific archives.
        yield
    @asynccontextmanager
    async def admit(original,outer):
        async with rolling_slot(original,outer), sem:
            from recovery_support import guard
            guard()
            authorize_task_once(original,outer)
            key=original['task_id']
            active[key]=dict(outer_round=outer,admitted_epoch=time.time())
            assert len(active)<=64
            save(RUN/'active-tasks.json',dict(epoch=time.time(),tasks=active,actual=len(active),limit=64))
            with (RUN/'task-admissions.jsonl').open('a') as f:
                f.write(json.dumps(dict(event='ADMIT',task_id=key,outer_round=outer,epoch=time.time(),actual=len(active)))+'\n')
            try:yield
            finally:
                active.pop(key)
                save(RUN/'active-tasks.json',dict(epoch=time.time(),tasks=active,actual=len(active),limit=64))
    async def one(original):
        home=task_home(RUN,GROUP,original['task_id']);home.mkdir(parents=True,exist_ok=True)
        # Approved single improvement episode, seeded only from immutable TRAIN initial state.
        from episode_seed import load_seed
        seed,previous_seed_record=load_seed(original)
        save(home/'training-initial-state-provenance.json',seed['provenance'])
        state=dict(round=1,target=.001,stopped=False,pool=copy.deepcopy(seed['pool']),bank=copy.deepcopy(seed['bank']),stagnation=0,totals=dict(completion_tokens=0,prompt_tokens=0,
            tool_calls=0,wall_seconds=0.,feature_proposal_calls=0,numerical_compositions=0,cpu_search_seconds=0.,prune_full_fits=0,prune_seconds=0.))
        assert horizon==1
        for outer in [2]:
            if state['stopped']:break
            folder=home/f'round-{outer:02d}';folder.mkdir(parents=True,exist_ok=True)
            summary=folder/'summary.json'
            if outer==1 and not summary.exists():
                async with admit(original,outer):
                    start=time.monotonic()
                    task,chosen=baseline.prompt(original,state['target'],[])
                    record=await solver(task,clients,tokenizer,folder,16384,original['seed'],25)
                    additions=[dict(c,outer_round=1) for c in record['candidates']]
                    merged=baseline.merge_pool([],additions)
                    if not merged:raise RuntimeError('Fresh initial episode has no valid candidate; preserve, do not retry task')
                    import numpy as np
                    names,_=resolve(merged[0]['code'],np.load(original['ground_truth']['fit_path'])['points'].shape[1]-1)
                    bank,rejected=update_bank([],merged,names,len(names))
                    save(folder/'feature-bank.json',bank)
                    terminal=await terminal_result(merged,original,folder)
                    target,stopped=baseline.next_target(state['target'],additions)
                    totals=dict(state['totals'])
                    totals.update(completion_tokens=record.get('total_completion_tokens',0),
                        prompt_tokens=sum(t['response'].get('usage',{}).get('prompt_tokens',0) for t in record['turns']),
                        tool_calls=len(record['tool_history']),wall_seconds=time.monotonic()-start)
                    assert len(record['turns'])<=25
                    save(folder/'native-trajectory-budget-check.json',validate_folder(folder))
                    save(summary,dict(task_id=original['task_id'],source=original['source'],group=GROUP,
                        outer_round=1,next_target=target,stopped=stopped,terminal=terminal,new_candidates=additions,
                        memory_candidates=[],totals=totals,inner_turns=len(record['turns']),feature_proposal_responses=0,
                        finish_reason=record['finish_reason'],fresh_exploration=False,
                        combined_completion_tokens=totals['completion_tokens'],bank_size=len(bank),
                        pysr_executed=False,composition_count=0,variant='shape',evaluation_model_checkpoint=60,
                        initial_episode_policy='Fresh sampling from round1; no imported trajectories'))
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
            async with admit(original,outer):
                start=time.monotonic()
                import numpy as np
                n_inputs=np.load(original['ground_truth']['fit_path'])['points'].shape[1]-1
                if not state['pool']:raise RuntimeError('No A candidate to establish variable signature')
                names,_=resolve(state['pool'][0]['code'],n_inputs)
                previous_record=previous_seed_record
                fresh=fresh_next(BRANCH,state['stagnation'])
                if fresh:
                    proposal=dict(features=[],rejected=[],usage={},assistant_responses=0,reason='Independent exploration replaces composition episode')
                    save(folder/'feature-proposal.json',proposal)
                else:
                    proposal=await propose(original,state['bank'],clients.proposer,tokenizer,folder,outer,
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
                bank=search.get('profiled_bank',bank)
                fits=await fit_compositions(search,original,folder,outer)
                initial_pool=baseline.merge_pool(state['pool'],fits['candidates'])
                before_prune=dict(children=[],audit=[],full_fits=0,seconds=0.)
                if VARIANT=='prune' and not fresh:
                    before_prune=await prune_phase(initial_pool,original,folder,outer,'before-solver')
                    initial_pool=baseline.merge_pool(initial_pool,before_prune['children'])
                visible=np.load(original['ground_truth']['fit_path'])['points']
                prompt_pool=prompt_view(initial_pool,visible) if VARIANT=='prune' else initial_pool
                task,chosen=baseline.prompt(original,state['target'],[] if fresh else prompt_pool)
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
                additions=fits['candidates']+before_prune['children']+[dict(c,outer_round=outer) for c in record['candidates']]
                merged=baseline.merge_pool(state['pool'],additions)
                after_prune=dict(children=[],audit=[],full_fits=0,seconds=0.)
                if VARIANT=='prune':
                    after_prune=await prune_phase(merged,original,folder,outer,'after-solver')
                    additions+=after_prune['children'];merged=baseline.merge_pool(merged,after_prune['children'])
                assert before_prune['full_fits']+after_prune['full_fits']<=6
                bank,rejected=update_bank(bank,additions,names,n_inputs)
                for c in fits['candidates']:
                    gain=max(0.,(best_mse(state['pool'])-c['mse'])/max(abs(best_mse(state['pool'])),1e-300))
                    for f in bank:
                        if f['id'] in c.get('feature_ids',[]):
                            f['last_combined_round']=outer;f['best_visible_relative_gain']=max(f.get('best_visible_relative_gain',0.),gain)
                save(folder/'feature-bank.json',bank);save(folder/'extraction-rejections.json',rejected)
                terminal_pool=[select_visible(merged,visible)] if VARIANT=='prune' else merged
                if VARIANT=='prune':save(folder/'visible-selection.json',dict(selected_code=terminal_pool[0]['code'],
                    selected_origin=terminal_pool[0].get('origin'),prune_accepted=terminal_pool[0].get('prune_accepted',False)))
                terminal=await terminal_result(terminal_pool,original,folder)
                target,stopped=baseline.next_target(state['target'],additions)
                totals=dict(state['totals'])
                totals['completion_tokens']+=record.get('total_completion_tokens',0)+spent
                totals['prompt_tokens']+=sum(t['response'].get('usage',{}).get('prompt_tokens',0) for t in record['turns'])+proposal['usage'].get('prompt_tokens',0)
                totals['tool_calls']+=len(record['tool_history']);totals['wall_seconds']+=time.monotonic()-start
                totals['feature_proposal_calls']+=proposal['assistant_responses'];totals['numerical_compositions']+=len(fits['candidates'])
                totals['cpu_search_seconds']+=search['seconds']
                totals['prune_full_fits']+=before_prune['full_fits']+after_prune['full_fits']
                totals['prune_seconds']+=before_prune['seconds']+after_prune['seconds']
                assert len(record['turns'])+proposal['assistant_responses']<=25
                save(folder/'native-trajectory-budget-check.json',validate_folder(folder))
                result=dict(task_id=original['task_id'],source=original['source'],group=GROUP,outer_round=outer,
                    next_target=target,stopped=stopped,terminal=terminal,new_candidates=additions,memory_candidates=chosen,totals=totals,
                    inner_turns=len(record['turns']),feature_proposal_responses=proposal['assistant_responses'],finish_reason=record['finish_reason'],fresh_exploration=fresh,
                    combined_completion_tokens=record.get('total_completion_tokens',0)+spent,
                    bank_size=len(bank),pysr_executed=search['pysr_executed'],composition_count=len(fits['candidates']),variant=VARIANT,
                    prune_full_fits=before_prune['full_fits']+after_prune['full_fits'],
                    shape_profiled_families=search.get('shape_profile',{}).get('profiled_families',0),
                    shape_accepted_initializations=search.get('shape_profile',{}).get('accepted_initializations',0))
                save(summary,result)
                stagnation=update_stagnation(state['stagnation'],best_mse(state['pool']),best_mse(merged),fresh)
                state=dict(round=outer,target=target,stopped=stopped,pool=merged,bank=bank,totals=totals,stagnation=stagnation)
                save(home/'state.json',state)
                status('EVALUATING',horizon=horizon,task_id=original['task_id'],outer_round=outer,reward=terminal['score'])
                print(json.dumps({k:result[k] for k in ['task_id','outer_round','bank_size','composition_count','inner_turns']}),flush=True)
    async def guarded(t):
        try:
            await one(t)
        except Exception as exc:
            save(fault_path(ARM,t['task_id']),dict(error=repr(exc),epoch=time.time(),resource_outcome='CAUGHT_EXCEPTION_AFTER_LEASE_RELEASE',no_automatic_retry=True))
            return repr(exc)
    failures=await asyncio.gather(*(guarded(t) for t in tasks))
    if any(failures):save(RUN/'resource-isolated-tasks.json',dict(epoch=time.time(),failed=sum(bool(f) for f in failures),healthy_tasks_continue=True))


def summarize(tasks,horizon):
    rows=[]
    for task in tasks:
        home=task_home(RUN,GROUP,task['task_id']);s=read(home/'state.json')
        assert s['round']>=horizon or s['stopped']
        rows.append(read(home/f'round-{min(s["round"],horizon):02d}'/'summary.json'))
    current=dict(completed=len(rows),expected=len(tasks),mean_reward=sum(r['terminal']['score'] for r in rows)/len(rows),
        acc_counts={k:sum(r['terminal'].get('metrics',{}).get('acc_'+k,0) for r in rows) for k in ['0.1','0.01','0.001']},
        totals={k:sum(r['totals'].get(k,0) for r in rows) for k in ['completion_tokens','prompt_tokens','feature_proposal_calls','numerical_compositions','cpu_search_seconds','wall_seconds']},rows=rows)
    comparison={GROUP:current}
    if STAGE=='full':
        reference=ROOT/'runs/llmsrbench-mixed-search-A-g0001-20261005'
        ref=reference/'comparisons'/f'synth-round-{horizon:02d}.json'
        if ref.exists():
            old=read(ref)['A'];comparison.update(A=old,delta_reward=current['mean_reward']-old['mean_reward'])
    save(RUN/'comparisons'/f'synth-round-{horizon:02d}.json',comparison)
    return current

def check_new_episodes(tasks,minimum_horizon=2):
    counts=dict(actual_episodes=0,valid_evaluator_calls=0,prune_full_fits=0,prune_accepted=0,
                shape_profiled_families=0,shape_accepted_initializations=0,fresh_episodes=0)
    for t in tasks:
        home=task_home(RUN,GROUP,t['task_id'])
        for p in home.glob('round-*/summary.json'):
            r=read(p)
            if r['outer_round']<minimum_horizon:continue
            folder=p.parent;record=read(folder/'solver-complete.json')
            validate_folder(folder)
            assert len(record['turns'])+r['feature_proposal_responses']<=25
            counts['actual_episodes']+=1
            counts['valid_evaluator_calls']+=sum(h['tool']=='equation_evaluator' and h['result'].get('valid',False) for h in record['tool_history'])
            counts['prune_full_fits']+=r.get('prune_full_fits',0)
            counts['shape_profiled_families']+=r.get('shape_profiled_families',0)
            counts['shape_accepted_initializations']+=r.get('shape_accepted_initializations',0)
            counts['fresh_episodes']+=bool(r.get('fresh_exploration'))
            assert r.get('prune_full_fits',0)<=6
            for q in folder.glob('*-prune.json'):
                counts['prune_accepted']+=sum(bool(a['accepted']) for a in read(q)['audit'])
            proposal=folder/'feature-proposal-messages.json'
            if proposal.exists():
                text=json.dumps(read(proposal));assert 'reward_path' not in text and 'ground_truth' not in text
            composition=read(folder/'composition-search.json')
            assert all(c['parameter_count']<=10 for c in composition.get('candidates',[]))
    assert counts['actual_episodes']>0 and counts['valid_evaluator_calls']>0,counts
    if VARIANT=='prune':assert counts['prune_full_fits']>0,counts
    if VARIANT=='shape':assert counts['shape_profiled_families']>0,counts
    return counts

async def work(clients,tokenizer,workers):
    tasks=read(RUN/'tasks-synth.json')
    assert len(tasks)==129 and {t['task_id'] for t in tasks}=={f'synth-{i:04d}' for i in range(129)}
    # Fixed native startup prefix; these exact scored rounds are reused by the full129 run.
    pilot=[tasks[i]for i in [0,1,3,4]]
    await evaluate(pilot,clients,tokenizer,workers,2)
    save(RUN/'native-startup-prefix-complete.json',dict(epoch=time.time(),tasks=[t['task_id']for t in pilot],max_outer=2,included_in_129=True,no_resampling_of_completed_rounds=True))
    for h in [1,5,10,20,40]:
        blocked={p.stem for p in faults(ARM)}
        eligible=[t for t in tasks if t['task_id'] not in blocked]
        await evaluate(eligible,clients,tokenizer,workers,h)
        if not faults(ARM):summarize(tasks,h)
        else:save(RUN/'resource-partial-coverage.json',dict(horizon=h,isolated=[p.stem for p in faults(ARM)],not_full_benchmark=True,no_partial_score_table=True))
    if faults(ARM):raise RuntimeError('Known isolated task failures; all other tasks reached native terminal; no automatic retries')
    save(RUN/'full-complete.json',dict(tasks=129,max_outer_rounds=40,variant='shape',evaluation_model_checkpoint=60))


def main():
    global FIT_SEM
    from transformers import AutoTokenizer
    multiprocessing.set_executable(str(ROOT/'envs/g-feature/bin/python'))
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        reuse=os.environ.get('GR_REUSE_FLEET')=='1'
        status('USING_FLEET' if reuse else 'STARTING_FLEET');engines=[] if reuse else start_fleet(RUN,ROOT,save)
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as workers:
            async def run():
                global FIT_SEM
                FIT_SEM=asyncio.Semaphore(8);clients=ClientPool(role='solver');clients.proposer=ClientPool(role='proposer')
                try:await work(clients,tokenizer,workers)
                finally:await asyncio.gather(clients.close(),clients.proposer.close())
            try:asyncio.run(run())
            finally:
                if not reuse:stop_fleet(engines)
        status('COMPLETE',tasks=len(read(RUN/'tasks-synth.json')),variant=VARIANT,stage=STAGE)
if __name__=='__main__':
    try:main()
    except Exception as e:status('FAILED',error=repr(e));raise
