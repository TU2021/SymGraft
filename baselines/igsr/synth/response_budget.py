"""Durable task-wide response accounting. Budget exhaustion is normal control flow."""
import json, sqlite3, time, os, math, hashlib, threading, uuid
from pathlib import Path

class BudgetExhausted(BaseException):
    # Intentionally bypass native Exception-only format/seed/API retries.
    pass

def save(path, obj):
    path=Path(path); tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False))
    tmp.replace(path)

class ResponseBudget:
    def __init__(self, out, limit=1000):
        self.out=Path(out); self.out.mkdir(parents=True,exist_ok=True)
        self.limit=limit; self.lock=threading.RLock()
        self.db=sqlite3.connect(self.out/'response-budget.sqlite3',timeout=30,check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL'); self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('CREATE TABLE IF NOT EXISTS config(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY, state TEXT, started REAL, finished REAL, prompt_hash TEXT, usage TEXT, error TEXT);')
        old=self.db.execute("SELECT v FROM config WHERE k='limit'").fetchone()
        if old and int(old[0])!=limit: raise ValueError('Cannot change existing task budget')
        self.db.execute("INSERT OR IGNORE INTO config VALUES('limit',?)",(str(limit),));self.db.commit()
        self.best=json.loads((self.out/'best-visible.json').read_text()) if (self.out/'best-visible.json').exists() else None
        self.completed_candidates=0
        self.flush()

    def totals(self):
        states=dict(self.db.execute('SELECT state,count(*) FROM calls GROUP BY state'))
        return dict(limit=self.limit,responses=states.get('RETURNED',0),uncertain=states.get('UNCERTAIN',0),inflight=states.get('RESERVED',0),confirmed_no_response=states.get('NO_RESPONSE',0),charged=sum(states.get(k,0) for k in ('RETURNED','UNCERTAIN','RESERVED')))

    def flush(self):
        with self.lock:
            totals=self.totals(); totals.update(pid=os.getpid(),epoch=time.time(),completed_candidates=self.completed_candidates,remaining=self.limit-totals['charged'])
            save(self.out/'response-budget.json',totals)
        return totals

    def freeze_prefixes(self):
        n=self.totals()['responses']
        for cap in (100,250,500,1000):
            p=self.out/('prefix-%d.json'%cap)
            if n>=cap and not p.exists():save(p,dict(response_horizon=cap,best_visible=self.best,epoch=time.time(),selection='native visible validation MSE; completed candidates only'))

    def reserve(self,messages):
        with self.lock:
            self.freeze_prefixes()
            self.db.execute('BEGIN IMMEDIATE')
            if self.totals()['charged']>=self.limit:
                self.db.rollback();raise BudgetExhausted('Task-wide response budget exhausted')
            digest=hashlib.sha256(json.dumps(messages,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            c=self.db.execute("INSERT INTO calls(state,started,prompt_hash) VALUES('RESERVED',?,?)",(time.time(),digest))
            ident=c.lastrowid;self.db.commit();self.flush();return ident

    def finish(self,ident,state,usage=None,error=None):
        with self.lock:
            self.db.execute('UPDATE calls SET state=?,finished=?,usage=?,error=? WHERE id=? AND state=\'RESERVED\'',(state,time.time(),json.dumps(usage or {}),error,ident));self.db.commit();self.flush()

    def wrap_completion(self, original):
        def completion(*args,**kwargs):
            if int(kwargs.get('n') or 1)!=1:raise ValueError('Native IGSR response budget requires n=1')
            ident=self.reserve(kwargs.get('messages',[]));start=time.time()
            try:
                # Native agent's explicit retry handler remains; avoid unobservable SDK retries.
                kwargs['num_retries']=0
                result=original(*args,**kwargs)
            except Exception as exc:
                status=getattr(exc,'status_code',None)
                state='NO_RESPONSE' if status in (400,401,403,404,413,422,429) else 'UNCERTAIN'
                self.finish(ident,state,error=repr(exc));raise
            usage=result.usage.to_dict() if getattr(result,'usage',None) is not None else {}
            self.finish(ident,'RETURNED',usage)
            with (self.out/'response-events.jsonl').open('a') as f:f.write(json.dumps(dict(id=ident,usage=usage,elapsed_seconds=time.time()-start,epoch=time.time()))+'\n')
            return result
        return completion

    def observe(self,state,exports):
        # Observe ONLY completed native post-pruning states; never before/pruned-away equations.
        self.completed_candidates+=1
        metric=float(state.metrics_test_after['mse'])
        matches=[v for v in exports if v['display']==state.equation_after]
        candidate=None
        if math.isfinite(metric) and matches:
            export=min(matches,key=lambda v:abs(v['visible_mse']-metric))
            candidate=dict(export,validation_mse=metric,node_id=state.node_id,iter_num=state.iter_num,response_count=self.totals()['responses'],terms_before=len(state.terms_before),terms_after=len(state.terms_after))
            if self.best is None or metric<self.best['validation_mse']:
                self.best=candidate;save(self.out/'best-visible.json',candidate)
        row=dict(epoch=time.time(),response_count=self.totals()['responses'],node_id=state.node_id,validation_mse=metric if math.isfinite(metric) else None,terms_before=len(state.terms_before),terms_after=len(state.terms_after),candidate=candidate)
        with (self.out/'candidate-events.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        self.flush()

    def finalize(self):
        self.freeze_prefixes();self.flush()
