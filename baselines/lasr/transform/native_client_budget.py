"""Durably reserve each LaSR native HTTP attempt before transport; never change its body."""
from pathlib import Path
import json,sqlite3,time,hashlib,os

def reserve(run,task,body,target):
    run=Path(run)
    if (run/'owned-transport-failures'/(task+'.json')).exists():
        raise RuntimeError('Owned transport is isolated; preserve prior charge and do not reserve again')
    body=str(body);payload=json.loads(body)
    assert '/lasr/'+task+'/' in str(target) and int(payload.get('n')or 1)==1
    db=sqlite3.connect(run/'response-budget.sqlite3',timeout=120,isolation_level=None)
    try:
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT count(*) FROM slots WHERE task=?',(task,)).fetchone()[0]>=1000:
            db.execute('ROLLBACK');return 0
        cid=db.execute('SELECT coalesce(max(id),0)+1 FROM slots').fetchone()[0]
        digest=hashlib.sha256(body.encode()).hexdigest();started=time.time()
        row=dict(call_id=cid,task_id=task,method='lasr',epoch=started,full_original_native_payload=payload,exact_native_HTTP_body=body,native_wire_sha256=digest,before_transport_and_SQL_reservation=True,charged_unknown_if_transport_unreturned=True)
        with(run/'native-client-wire-starts.jsonl').open('a')as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        db.execute('INSERT INTO slots(id,method,task,started,status,native_payload_sha)VALUES(?,?,?,?,?,?)',(cid,'lasr',task,started,'reserved_or_uncertain',digest));db.execute('COMMIT');return cid
    finally:db.close()

def install(run,task,out):
    from pysr.julia_import import jl
    # PythonCall executes only this task's resource accounting callback.
    jl.sr_native_reserve_callback=lambda body,target:reserve(run,task,body,target)
    jl.sr_native_budget_path='/lasr/'+task+'/'
    jl.seval('''
    using PythonCall
    const HTTP = Base.require(Base.PkgId(Base.UUID("cd3eb016-35fb-5094-929b-558a96fad6f3"), "HTTP"))
    function sr_native_budget_layer(handler)
        return function(req; kw...)
            if !occursin(sr_native_budget_path, req.target) || !endswith(req.target, "/chat/completions")
                return handler(req; kw...)
            end
            body_copy = copy(req.body)
            body = body_copy isa IO ? String(read(body_copy)) : String(body_copy)
            cid = pyconvert(Int, sr_native_reserve_callback(body, req.target))
            if cid == 0
                response = HTTP.Response(429, ["Content-Type"=>"application/json"], raw"""{"error":{"message":"Original task-global1000 charged response ceiling"}}""")
                response.request = req
                throw(HTTP.StatusError(Int16(429), req.method, req.target, response))
            end
            HTTP.setheader(req, "X-SR-Reservation"=>string(cid))
            return handler(req; kw...)
        end
    end
    HTTP.pushlayer!(sr_native_budget_layer)
    ''')
    (Path(out)/'native-client-budget-installed.json').write_text(json.dumps(dict(phase='PASS',task_id=task,per_task1000_charged_before_transport=True,body_unchanged=True,unknown_never_reset=True,GP_budget_unchanged=True,epoch=time.time()),indent=2))
