"""Profile small nonlinear feature families before conditional residual screening."""
import copy,math,time
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from features import digest,feature_values
from compose_effective import matrix
from s1sr.formula import compile_formula

POLICY=dict(max_profiled_families=6,max_shape_parameters=2,max_initializations_per_family=2,
            max_objective_evaluations=192,minimum_relative_gain=1e-6)

def profile_bank(bank,points,best,seed,outer_round):
    started=time.monotonic();original=copy.deepcopy(bank);audit=[];rng=np.random.default_rng(seed)
    names=original[0]['names'];y=points[:,0]
    if best:
        fn=compile_formula(best['code'],len(names))
        with np.errstate(all='ignore'):pred=np.asarray(fn(*points[:,1:].T,np.asarray(best['params'])),dtype=float)
        if pred.ndim==0:pred=np.full(len(points),float(pred))
        residual=y-pred
    else:residual=y-y.mean()
    residual=residual-residual.mean()
    if not np.isfinite(residual).all():raise ValueError('Nonfinite visible residual')
    # Protected raw/parent components are held fixed for the profiling screen.
    protected=[f for f in original if any(s.get('kind')=='raw' or (best and s.get('code_sha256')==digest(best['code']))
                                         for s in f['sources'])]
    _,Z,_=matrix(protected,points)
    if Z.shape[1]:
        U,s,_=np.linalg.svd(Z,full_matrices=False);rank=int(np.sum(s>max(s[0],1e-30)*1e-10));Q=U[:,:rank]
    else:Q=np.empty((len(y),0))
    target=residual-Q@(Q.T@residual);energy=float(target@target)
    if energy<1e-24*max(float((y-y.mean())@(y-y.mean())),1e-30):
        return original,dict(audit=[],profiled_families=0,accepted_initializations=0,reason='No remaining visible residual',seconds=time.monotonic()-started)
    owners=defaultdict(set)
    for f in original:
        for k in f['parameter_keys']:owners[k].add(f['structure_id'])
    candidates=[];seen=set()
    for f in reversed(original):
        n=len(f['initial_parameters'])
        if n<1 or n>POLICY['max_shape_parameters'] or f['structure_id'] in seen:continue
        if any(len(owners[k])>1 for k in f['parameter_keys']):
            audit.append(dict(feature_id=f['id'],status='skip_shared_cross_family_parameters'));continue
        seen.add(f['structure_id']);candidates.append(f)
    new=[f for f in candidates if any(s.get('kind')=='proposed' and s.get('outer_round')==outer_round for s in f['sources'])]
    old=[f for f in candidates if f not in new]
    if old:
        offset=outer_round%len(old);old=old[offset:]+old[:offset]
    selected=(new+old)[:POLICY['max_profiled_families']];additions=[]
    for f in selected:
        q0=np.asarray(f['initial_parameters'],dtype=float);n=len(q0);evaluations=0;best_q=q0.copy();best_loss=float('inf')
        samples=[];local=copy.deepcopy(f)
        def loss(q):
            nonlocal evaluations,best_loss,best_q
            if evaluations>=POLICY['max_objective_evaluations']:raise RuntimeError('profile evaluation budget')
            evaluations+=1;local['initial_parameters']=list(map(float,q))
            try:
                with np.errstate(all='ignore'):
                    col=feature_values(local,points);col=col-col.mean();u=col-Q@(Q.T@col);norm=float(u@u)
                    projection=float(u@target)
                if not math.isfinite(norm) or not math.isfinite(projection):
                    raise ValueError('Nonfinite shape-screen statistics')
                value=max(0.,1-projection**2/(max(norm,1e-30)*energy)) if norm>1e-24 else 1.
                if not math.isfinite(value):value=1.
            except (ValueError,ArithmeticError,TypeError,IndexError):value=1.
            if value<best_loss:best_loss=value;best_q=np.asarray(q,dtype=float).copy()
            samples.append((value,np.asarray(q,dtype=float).copy()));return value
        initial_loss=loss(q0)
        span=max(float(np.ptp(points[:,1:],axis=0).max()),1e-6)
        width=np.maximum(2*np.abs(q0),4/span)
        bounds=list(zip(q0-width,q0+width))
        probes=[np.array([x]) for x in np.linspace(bounds[0][0],bounds[0][1],65)] if n==1 else [
            q0+rng.uniform(-1,1,n)*width for _ in range(32)]
        for q in probes:loss(q)
        starts=[q for _,q in sorted(samples,key=lambda t:t[0])[:3]]
        for start in starts:
            try:
                if n==1:
                    margin=2*width[0]/64
                    local_bounds=(max(bounds[0][0],start[0]-margin),min(bounds[0][1],start[0]+margin))
                    minimize_scalar(lambda v:loss(np.array([v])),method='bounded',bounds=local_bounds,
                                    options=dict(maxiter=50,xatol=1e-10))
                else:
                    minimize(loss,start,method='L-BFGS-B',bounds=bounds,
                             options=dict(maxiter=30,maxfun=60,ftol=1e-14,gtol=1e-8))
            except RuntimeError:break
        improvement=initial_loss-best_loss
        accepted=improvement>POLICY['minimum_relative_gain']
        entry=dict(feature_id=f['id'],family_id=f['structure_id'],initial_parameters=q0.tolist(),
                   optimized_parameters=best_q.tolist(),initial_normalized_residual_loss=initial_loss,
                   optimized_normalized_residual_loss=best_loss,conditional_gain=improvement,
                   evaluations=evaluations,bounds=[list(b) for b in bounds],accepted=bool(accepted))
        if accepted:
            variant=copy.deepcopy(f);variant['initial_parameters']=best_q.tolist()
            variant['id']=digest([f['structure_id'],[round(x,8) for x in best_q]])
            # Alternative seeds are independent features; cross-family shared parameters were excluded above.
            variant['parameter_keys']=['shape:'+variant['id']+':'+str(i) for i in range(n)]
            variant['sources'].append(dict(kind='shape_profile',outer_round=outer_round,source_feature=f['id'],
                                            conditional_gain=float(improvement)))
            additions.append(variant)
        audit.append(entry)
    merged={f['id']:f for f in original}
    for f in additions:merged.setdefault(f['id'],f)
    return list(merged.values()),dict(audit=audit,profiled_families=len(selected),accepted_initializations=len(additions),
        objective_evaluations=sum(a.get('evaluations',0) for a in audit),seconds=time.monotonic()-started,
        policy=POLICY,input_scope='Visible fitting observations and incumbent only')
