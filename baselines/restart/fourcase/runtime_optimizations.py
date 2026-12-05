"""Execution-only services for native RESTART and DrSR evaluators.

No replacement optimizer, smaller dataset or reduced search budget.
"""
import atexit,copy,hashlib,json,multiprocessing as mp,os,random,time
from pathlib import Path
import numpy as np


def emit(kind, **fields):
    folder=os.environ.get('SR_BASELINE_COST_DIR')
    if not folder:return
    row=dict(kind=kind,pid=os.getpid(),epoch=time.time(),**fields)
    fd=os.open(str(Path(folder)/'runtime-events.jsonl'),os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    try:os.write(fd,(json.dumps(row,default=str)+'\n').encode())
    finally:os.close(fd)


class Reply:
    def __init__(self):self.result=None
    def put(self,result):self.result=result


def worker_loop(connection, kind, cache_model=True):
    """A fresh function namespace/regressor per job, a cached neural model only."""
    if kind=='e2e':
        import torch
        from methods.RESTART import evaluator
        real_load=torch.load;cached={}
        def model_load(path,*args,**kwargs):
            key=str(Path(path).resolve())
            if not cache_model:return real_load(path,*args,**kwargs)
            if key not in cached:
                began=time.monotonic();cached[key]=real_load(path,*args,**kwargs)
                emit('e2e_model_load',seconds=time.monotonic()-began,path=key)
            return cached[key]
        torch.load=model_load
    else:
        from drsr_420 import evaluator
    connection.send(('READY',os.getpid()))
    while True:
        payload=connection.recv()
        if payload is None:break
        job=payload['job_id'];start=time.monotonic();reply=Reply()
        try:
            if 'np_state' in payload:np.random.set_state(payload['np_state'])
            if 'seed' in payload:
                seed=payload['seed'];random.seed(seed);np.random.seed(seed)
                if kind=='e2e':torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            if kind=='e2e':
                evaluator._e2e_child_once(payload['X_desc'],payload['y_desc'],payload['var_names'],reply)
            else:
                sandbox=evaluator.LocalSandbox()
                sandbox._compile_and_run_function(payload['program'],payload['function_to_run'],payload['function_to_evolve'],payload['dataset'],payload['numba'],reply)
            result=reply.result
            connection.send(('RESULT',job,result,time.monotonic()-start,time.monotonic()))
            emit(kind+'_job',job_id=job,seconds=time.monotonic()-start,ok=result is not None)
        except Exception as error:
            connection.send(('ERROR',job,repr(error),time.monotonic()-start))
            emit(kind+'_error',job_id=job,error=repr(error))
    connection.close()


class Service:
    def __init__(self,kind,cache_model=True):
        self.kind=kind;self.cache_model=cache_model;self.process=None;self.pipe=None;self.counter=0;self.last_duration=None
        atexit.register(self.close)
    def start(self):
        if self.process is not None and self.process.is_alive():return
        self.close();ctx=mp.get_context('spawn');a,b=ctx.Pipe()
        self.pipe=a;self.process=ctx.Process(target=worker_loop,args=(b,self.kind,self.cache_model),daemon=True)
        self.process.start();b.close()
        if not a.poll(120):self.close();raise RuntimeError(self.kind+' worker initialization timed out')
        message=a.recv();assert message[0]=='READY',message
        emit(self.kind+'_worker_ready',worker_pid=self.process.pid)
    def submit(self,payload,timeout):
        self.start();self.counter+=1;self.job_id=self.counter
        self.pipe.send(dict(payload,job_id=self.job_id));self.deadline=time.monotonic()+timeout;self.started=time.monotonic();self.last_duration=None
    def ready(self):return self.pipe is not None and self.pipe.poll(0)
    def collect(self):
        while not self.ready():
            if self.process is None or not self.process.is_alive() or time.monotonic()>=self.deadline:
                emit(self.kind+'_timeout',job_id=self.job_id);self.close();return None
            time.sleep(.005)
        try:message=self.pipe.recv()
        except EOFError:self.close();return None
        assert message[1]==self.job_id, 'Stale worker result'
        if message[0]=='ERROR':emit(self.kind+'_error',error=message[2]);return None
        if message[4]>self.deadline:
            emit(self.kind+'_timeout',job_id=self.job_id);self.close();return None
        self.last_duration=message[3]
        return message[2]
    def close(self):
        if self.process is not None:
            if self.process.is_alive():self.process.terminate()
            self.process.join(timeout=5)
            if self.process.is_alive():self.process.kill();self.process.join(timeout=5)
            self.process=None
        if self.pipe is not None:self.pipe.close();self.pipe=None


_E2E=None

def install_restart():
    global _E2E
    from methods.RESTART import evaluator
    native=evaluator._run_e2e_once
    _E2E=Service('e2e')
    def persistent_once(X,y,var_names,timeout_seconds):
        from multiprocessing import shared_memory
        # Preserve the one-off branch's 2000-point sampling and variable renaming.
        if len(X)>2000:
            indices=np.random.choice(len(X),2000,replace=False);X=X[indices];y=y[indices]
        X=np.ascontiguousarray(X);y=np.ascontiguousarray(y)
        sx=shared_memory.SharedMemory(create=True,size=X.nbytes);sy=shared_memory.SharedMemory(create=True,size=y.nbytes)
        np.ndarray(X.shape,dtype=X.dtype,buffer=sx.buf)[:]=X
        np.ndarray(y.shape,dtype=y.dtype,buffer=sy.buf)[:]=y
        try:
            # Per-job seeds replace fresh spawned-process entropy; not inherited model state.
            seed=(int(os.environ['SR_SEARCH_SEED'])+_E2E.counter*1000003)%(2**31)
            _E2E.submit(dict(X_desc=(sx.name,X.shape,str(X.dtype)),y_desc=(sy.name,y.shape,str(y.dtype)),var_names=var_names,seed=seed),timeout_seconds)
            result=_E2E.collect();emit('e2e_request',seconds=time.monotonic()-_E2E.started,ok=result is not None)
            return result
        finally:
            sx.close();sy.close();sx.unlink();sy.unlink()
    evaluator._run_e2e_once=persistent_once
    emit('restart_optimization_installed',model_cache=True,regressor_reset_each_job=True,point_limits=[2000,200],native_helper_reused=True)
    return native


_BATCH=None

class Batch:
    def __init__(self):self.workers=[Service('drsr') for _ in range(4)];self.rows=[]
    def prepare(self,sampler,samples,prompt):
        from drsr_420 import evaluator
        assert len(sampler._evaluators)==1, 'Ordered native RNG compatibility requires one evaluator'
        ev=sampler._evaluators[0];assert len(ev._inputs)==1
        test_input=next(iter(ev._inputs));self.rows=[]
        # Parent np.random.choice(single evaluator) does not consume RNG. Registrations are serialized.
        state=np.random.get_state()
        if time.time()-sampler._database._last_reset_time+ev._timeout_seconds>=sampler._database._config.reset_period:
            emit('drsr_serial_fallback',reason='island reset can change parent RNG during this batch');return
        for worker in self.workers[:len(samples)]:worker.start()
        for worker,sample in zip(self.workers,samples):
            _,program=evaluator._sample_to_program(sample,prompt.version_generated,ev._template,ev._function_to_evolve)
            worker.submit(dict(program=program,function_to_run=ev._function_to_run,function_to_evolve=ev._function_to_evolve,dataset=ev._inputs[test_input],numba=ev._sandbox._numba_accelerate,np_state=state),ev._timeout_seconds)
            self.rows.append(dict(worker=worker,program=program,started=worker.started))
        # Gather without consuming deadline serially; all four clocks started at dispatch.
        for row in self.rows:
            row['raw']=row['worker'].collect();row['seconds']=row['worker'].last_duration if row['worker'].last_duration is not None else ev._timeout_seconds
        emit('drsr_batch',candidates=len(samples),workers=min(4,len(samples)))
    def run(self,sandbox,program,*args,**kwargs):
        assert self.rows and self.rows[0]['program']==program,'Original candidate registration order changed'
        row=self.rows.pop(0);raw=row['raw'];sandbox._last_params=None;sandbox._runtime_seconds=row['seconds']
        if raw is None:return (None,False,'timeout01'),None
        if len(raw) in (4,5):
            grade,res,ok,remark=raw[:4]
            if len(raw)==5:sandbox._last_params=raw[4]
            return (grade,ok,remark),res
        return raw,None


def prepare_drsr_batch(sampler,samples,prompt):
    if _BATCH is not None:_BATCH.prepare(sampler,samples,prompt)


def install_drsr():
    global _BATCH
    from drsr_420 import evaluator
    _BATCH=Batch();native=evaluator.LocalSandbox.run
    def run(self,program,*args,**kwargs):
        if _BATCH.rows:return _BATCH.run(self,program,*args,**kwargs)
        self._runtime_seconds=None
        return native(self,program,*args,**kwargs)
    evaluator.LocalSandbox.run=run
    emit('drsr_optimization_installed',workers=4,ordered_commit=True,starts=5,maxiter=200,gtol=1e-10,eps=1e-12)
