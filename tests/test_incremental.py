"""Meaningful mechanism tests and actual sandbox fits for both variants."""
import argparse,copy,json,os,sys,time
from pathlib import Path
import numpy as np
from features import make_feature,digest
from prune import deletion_proposals,prune_one,select_visible,equivalent_child,complexity
from shape_profile import profile_bank
from s1sr.formula import compile_formula
from s1sr.metrics import metrics
from s1sr.executor import execute
os.environ['S1_SR_SANDBOX_IMAGE']='s1-sr-tools:mixed-fit-20261005'

def predictions(code,points,params):
    fn=compile_formula(code,points.shape[1]-1)
    with np.errstate(all='ignore'):return np.asarray(fn(*points[:,1:].T,np.array(params,dtype=float)),dtype=float)

def candidate(code,params,points):
    m=metrics(points[:,0],predictions(code,points,params))
    return dict(code=code,params=params,valid=True,**m)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    rng=np.random.default_rng(732190);x=rng.uniform(-2,2,300);t=rng.uniform(.3,10,300)
    points=np.column_stack([2*x+1,x,t]);passed=[]
    code='def equation(x,t,params):\n    return params[0]*x + params[1] + 1e-10*params[2]/t'
    parent=candidate(code,[2.,1.,1.]+[1.]*7,points)
    proposals=deletion_proposals(parent,points);assert 1<=len(proposals)<=3
    passed.append('Bounded deletion proposals')
    def fit(code,label):
        r=execute(dict(mode='fit',fit_method='mixed',code=code,fit_points=points.tolist()),timeout=90)
        return r,r.pop('fit_diagnostics',None)
    result=prune_one(parent,points,fit,2,'mechanism')
    accepted=[c for c in result['children'] if c['prune_accepted']]
    assert accepted,result
    chosen=select_visible([parent]+result['children'],points)
    assert chosen['code']!=parent['code'] and chosen['prune_accepted']
    assert result['full_fits']<=3
    passed.extend(['Actual Docker mixed refits','Near-equivalent simpler candidate is selected','Pruning fit budget'])
    # Important low-amplitude structure must survive the equivalence gate.
    pts=np.column_stack([2*x+1+0.01*np.sin(1.35*t),x,t])
    necessary=candidate('def equation(x,t,params):\n    return 2*x+1+0.01*np.sin(1.35*t)',[1.]*10,pts)
    removed=candidate('def equation(x,t,params):\n    return 2*x+1',[1.]*10,pts)
    assert not equivalent_child(necessary,removed,pts)
    passed.append('Necessary small periodic term is not accepted for deletion')
    # Independent amplitude collapse preserves predictions and reduces free slots.
    pts2=np.column_stack([6*x+4*t,x,t])
    amp=candidate('def equation(x,t,params):\n    return params[0]*params[1]*x+params[2]*t',[2.,3.,4.]+[1.]*7,pts2)
    merged=[c for c in deletion_proposals(amp,pts2) if c['edit']=='merge_independent_amplitudes']
    assert merged and np.allclose(predictions(merged[0]['code'],pts2,[1.]*10),pts2[:,0],rtol=1e-12,atol=1e-12)
    assert complexity(merged[0]['code'],2)[0]==2
    shared=candidate('def equation(x,t,params):\n    return params[0]*params[1]*x+params[0]*t',[2.,3.]+[1.]*8,np.column_stack([6*x+2*t,x,t]))
    assert all(c['edit']!='merge_independent_amplitudes' for c in deletion_proposals(shared,np.column_stack([6*x+2*t,x,t])))
    passed.extend(['Independent amplitude merge preserves model predictions','Shared amplitudes are preserved'])
    signed=candidate('def equation(x,t,params):\n    return params[0]*x-(params[1]*t-params[2])',[2.,3.,4.]+[1.]*7,np.column_stack([2*x-3*t+4,x,t]))
    signed_proposals=deletion_proposals(signed,np.column_stack([2*x-3*t+4,x,t]))
    assert any(np.allclose(predictions(c['code'],pts2,[1.]*10),2*x+4) for c in signed_proposals)
    passed.append('Subtraction signs survive AST deletion')
    # Frequency rescue under a strong linear component.
    pts3=np.column_stack([100*x+0.2*np.sin(1.35*t),x,t])
    best=candidate('def equation(x,t,params):\n    return 100*x',[1.]*10,pts3)
    bank=[make_feature(n,['x','t'],[],'raw',dict(kind='raw')) for n in ['x','t']]
    sine=make_feature('np.sin(params[0]*t)',['x','t'],[1.1],'frequency',dict(kind='proposed',outer_round=2))
    bank.append(sine)
    profiled,audit=profile_bank(bank,pts3,best,40217,2)
    added=[f for f in profiled if f['id'] not in {g['id'] for g in bank}]
    assert added and abs(abs(added[0]['initial_parameters'][0])-1.35)<1e-3,audit
    assert audit['objective_evaluations']<=192*6
    assert bank[-1]['initial_parameters']==[1.1]
    passed.extend(['Wrong frequency seed is rescued','Original bank is immutable','Shape profiling evaluation budget'])
    zero_points=np.column_stack([100*x,x,t])
    unchanged,zero=profile_bank(bank,zero_points,best,40217,2)
    assert zero['profiled_families']==0 and len(unchanged)==len(bank)
    passed.append('Zero residual does not trigger unnecessary profiling')
    shared_bank=copy.deepcopy(bank)
    cosine=make_feature('np.cos(params[0]*t)',['x','t'],[1.1],'frequency',dict(kind='historical'))
    shared_bank.append(cosine)
    _,sa=profile_bank(shared_bank,pts3,best,40217,2)
    assert sa['profiled_families']==0
    passed.append('Shared shape parameters across families are not split')
    # Nonfinite projection statistics must not be clipped into a perfect score.
    huge_x=np.linspace(.99,1.,120);huge_y=1e10*np.sin(80*huge_x)
    huge_points=np.column_stack([huge_y,huge_x])
    huge_feature=make_feature('params[0]*np.exp(700*x)',['x'],[1.],
                              'overflow',dict(kind='proposed',outer_round=2))
    _,overflow=profile_bank([huge_feature],huge_points,None,17,2)
    assert overflow['accepted_initializations']==0
    assert overflow['audit'][0]['initial_normalized_residual_loss']==1.,overflow
    passed.append('Overflowed screening statistics are rejected rather than scored as perfect')
    from features import export_sum
    exported=export_sum([added[0]],[.2],0,['x','t'])
    # The optimized shape remains a free parameter after export.
    fn=compile_formula(exported['code'],2);p=np.ones(10);a=np.asarray(fn(x,t,p))
    p[0]+=.1;b=np.asarray(fn(x,t,p));assert not np.allclose(a,b)
    r=execute(dict(mode='fit',fit_method='mixed',code=exported['code'],fit_points=np.column_stack([.2*np.sin(1.35*t),x,t]).tolist()),timeout=90)
    assert r.get('valid') and r['fit']['mse']<1e-10,r
    passed.extend(['Profiled nonlinear shape remains tunable','Actual exported shape joint-refit succeeds'])
    report=dict(passed=len(passed),tests=passed,prune=result,shape=audit,shape_joint_fit=r,
                scope='Trusted generated data, no benchmark reference or hidden labels',completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(dict(passed=len(passed),output=args.output)))
if __name__=='__main__':main()
