"""No-inference semantic fixtures for the three scientific interventions."""
import asyncio
import copy
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import numpy as np
from ablation import archive_view, freeze_internal, marginal_selection
from features import make_feature, export_sum, export_pysr, digest, feature_values
from compose_effective import active_selection
from s1sr.formula import compile_formula, validate


def predictions(item, x, params):
    return compile_formula(item['code'], 1)(x, params)


def main():
    code = 'def equation(x, params):\n    return np.sin(params[0]*x)'
    incumbent = dict(code=code, params=[2.]+[1.]*9)
    raw = make_feature('x', ['x'], [], 'raw', dict(kind='raw'))
    inc = make_feature('np.sin(params[0]*x)', ['x'], [2.], 'shared',
                       dict(kind='historical', code_sha256=digest(code), fit_mse=.2))
    historical = make_feature('np.cos(params[0]*x)', ['x'], [3.], 'old',
                              dict(kind='historical', code_sha256='other'))
    current = make_feature('np.exp(params[0]*x)', ['x'], [.1], 'new', dict(kind='proposed', outer_round=6))
    shape_old = copy.deepcopy(historical); shape_old['id']='shape-old'
    shape_old['sources']=[dict(kind='shape_profile', source_feature=historical['id'])]
    shape_inc = copy.deepcopy(inc); shape_inc['id']='shape-inc'
    shape_inc['sources']=[dict(kind='shape_profile', source_feature=inc['id'])]
    multi = copy.deepcopy(historical); multi['id']='multi'; multi['sources'].append(dict(kind='proposed', outer_round=6))
    bank=[raw,inc,historical,current,shape_old,shape_inc,multi]
    original=copy.deepcopy(bank)
    retained,_=archive_view(bank,incumbent,6)
    assert {f['id'] for f in retained}=={raw['id'],inc['id'],current['id'],'shape-inc','multi'}
    assert bank==original
    retained,_=archive_view(bank,incumbent,7)
    assert current['id'] not in {f['id'] for f in retained}

    x=np.linspace(-2,2,501); points=np.column_stack((np.sin(2*x),x))
    for exporter in ['sparse','pysr']:
        item=(export_sum([inc,inc],[1.,.5],.2,['x']) if exporter=='sparse'
              else export_pysr('F0 + 0.2*F1', [inc,inc], ['x']))
        fixed=freeze_internal(item); validate(fixed['code'],1)
        assert fixed['parameter_count']==item['parameter_count']<=10
        assert fixed['parameter_registry']==item['parameter_registry']
        p=np.ones(10)
        assert np.allclose(predictions(item,x,p), predictions(fixed,x,p), rtol=1e-12,atol=1e-12)
        q=p.copy()
        for slot in fixed['internal_freeze_audit']['frozen_slots']: q[slot]+=1.3
        assert np.allclose(predictions(fixed,x,p),predictions(fixed,x,q))
        assert not np.allclose(predictions(item,x,p),predictions(item,x,q))
    # Correlated alternatives can rank differently under target vs residual gain.
    rng=np.random.default_rng(77); z=rng.normal(size=(301,4)); z-=z.mean(axis=0); z/=np.linalg.norm(z,axis=0)
    y=10*z[:,0]+z[:,1]; data=np.column_stack((y,z[:,0]))
    fs=[dict(id=str(i),structure_id=str(i),sources=[]) for i in range(4)]
    best=dict(code='def equation(x, params):\n    return params[0]*x', params=[10.]+[1.]*9)
    c,_,_=active_selection(fs,z,data,best,maximum=1)
    s,_,_=marginal_selection(fs,z,data,best,maximum=1)
    assert c==[1] and s==[0], (c,s)
    fs[2]['sources']=[dict(kind='raw')]
    selected,_,_=marginal_selection(fs,z,data,best,maximum=2)
    assert selected[0]==2 and len(selected)==2

    async def wire_fixture():
        from wire_audit import wrap_clients
        class Fake:
            def __init__(self): self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
            async def create(self,**kw):
                await asyncio.sleep(0)
                if kw.get('fail'): raise RuntimeError('fixture transport failure')
                return SimpleNamespace(model_dump=lambda:dict(id=str(kw['number']),usage=dict(prompt_tokens=3,completion_tokens=2)))
            async def close(self): pass
        with tempfile.TemporaryDirectory() as tmp:
            os.environ['GR_RUN'] = tmp
            os.environ['GR_EVAL_SERVED_MODEL'] = 'mock-model'
            clients = wrap_clients([Fake()])
            results=await asyncio.gather(*(clients[0].create(model='mock-model', number=i, fail=i==63) for i in range(64)),return_exceptions=True)
            with sqlite3.connect(Path(tmp)/'request-ledger.sqlite3') as db:
                counts=dict(db.execute('SELECT phase,COUNT(*) FROM calls GROUP BY phase'))
            assert counts==dict(RETURNED=63,UNCERTAIN=1),counts
            assert len((Path(tmp)/'wire-requests.jsonl').read_text().splitlines())==64
            assert len((Path(tmp)/'wire-responses.jsonl').read_text().splitlines())==63
    asyncio.run(wire_fixture())
    print(json.dumps(dict(phase='PASS',archive_provenance=True,shared_internal_freeze=True,
        marginal_vs_conditional=True,wire_concurrency64=True,new_model_calls=0,native_fits=0)))


if __name__=='__main__':main()
