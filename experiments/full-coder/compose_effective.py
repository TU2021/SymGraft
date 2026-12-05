"""Fit-visible residual selection, family management and feasible composition."""
from pathlib import Path
import time
import numpy as np
from features import feature_values, export_sum, export_pysr, digest
from s1sr.formula import compile_formula

POLICY=dict(max_active_features=24,max_terms=6,beam_width=4,max_exports=8,
    max_family_initializations=2,pysr_iterations=40,pysr_populations=8,
    pysr_population_size=30,pysr_maxsize=15,pysr_timeout_seconds=20,pysr_precision=64)


def matrix(bank,points):
    valid=[];cols=[];audit=[]
    for f in bank:
        try:
            col=feature_values(f,points);mean=float(np.mean(col));centered=col-mean
            norm=float(np.linalg.norm(centered))
            if not np.isfinite(norm) or norm<=1e-12*max(1.,float(np.linalg.norm(col))):
                raise ValueError('Constant or numerically unstable feature')
            normalized=centered/norm
            if any(np.allclose(normalized,c,rtol=1e-10,atol=1e-12)
                   or np.allclose(normalized,-c,rtol=1e-10,atol=1e-12) for c in cols):
                raise ValueError('Numerically duplicate on visible points')
            valid.append(f);cols.append(normalized)
            audit.append(dict(feature_id=f['id'],status='retained',mean=mean,norm=norm))
        except (ValueError,ArithmeticError,TypeError,IndexError) as e:
            audit.append(dict(feature_id=f['id'],status='excluded_for_this_search',reason=str(e)))
    return valid,np.column_stack(cols) if cols else np.empty((len(points),0)),audit


def active_selection(features,Z,points,best,maximum=24,family_limit=2):
    y=points[:,0];centered=y-y.mean();residual=centered.copy();best_hash=None
    if best:
        fn=compile_formula(best['code'],points.shape[1]-1)
        with np.errstate(all='ignore'):
            pred=np.asarray(fn(*points[:,1:].T,np.asarray(best['params'])),dtype=float)
        if pred.ndim==0:pred=np.full(len(y),float(pred))
        if pred.shape!=(len(y),) or not np.isfinite(pred).all():
            raise ValueError('Stored best cannot produce a finite visible residual')
        residual=y-pred;residual-=residual.mean();best_hash=digest(best['code'])
    selected=[];family_counts={};audit=[]
    def add(i,reason):
        f=features[i];family=f['structure_id']
        if i in selected or len(selected)>=maximum or family_counts.get(family,0)>=family_limit:return False
        if any(features[j]['structure_id']==family and abs(float(Z[:,i]@Z[:,j]))>.995 for j in selected):return False
        selected.append(i);family_counts[family]=family_counts.get(family,0)+1
        audit.append(dict(feature_id=f['id'],family_id=family,reason=reason));return True
    for i,f in enumerate(features):
        if any(s.get('kind')=='raw' for s in f['sources']):add(i,'raw_input')
    if best_hash:
        order=sorted(range(len(features)),key=lambda i:min(
            [s.get('fit_mse',float('inf')) for s in features[i]['sources']
             if s.get('code_sha256')==best_hash]+[float('inf')]))
        for i in order:
            if any(s.get('code_sha256')==best_hash for s in features[i]['sources']):add(i,'incumbent_component')
    target=residual if np.linalg.norm(residual)>1e-12*max(np.linalg.norm(centered),1e-30) else centered
    while len(selected)<min(maximum,len(features)):
        if selected:
            U,s,_=np.linalg.svd(Z[:,selected],full_matrices=False)
            rank=int(np.sum(s>max(s[0],1e-30)*1e-10));Q=U[:,:rank]
            innovation=Z-Q@(Q.T@Z);remaining=target-Q@(Q.T@target)
        else:innovation=Z;remaining=target
        norms=np.sum(innovation*innovation,axis=0)
        gains=np.square(innovation.T@remaining)/np.maximum(norms,1e-30);gains[norms<1e-14]=-1
        accepted=False
        for i in [i for i in np.argsort(-gains) if i not in selected]:
            if gains[i]<0:continue
            if add(int(i),'conditional_residual_gain'):
                audit[-1]['screen_gain']=float(gains[i]);accepted=True;break
        if not accepted:break
    return selected,audit,float(np.mean(residual**2))


def parameter_cost(features,intercept=True):
    return len({k for f in features for k in f['parameter_keys']})+len(features)+int(intercept)


def compose(bank,fit_path,names,folder,seed,use_pysr=True,policy=None,best=None):
    cfg=dict(POLICY,**(policy or {}));started=time.monotonic()
    points=np.load(fit_path)['points'];y=points[:,0]
    features,Z,audit=matrix(bank,points)
    if not features:return dict(candidates=[],audit=audit,seconds=time.monotonic()-started,pysr_executed=False)
    selected,selection_audit,residual_mse=active_selection(features,Z,points,best,
        cfg['max_active_features'],cfg['max_family_initializations'])
    features=[features[i] for i in selected]
    X=np.column_stack([feature_values(f,points) for f in features])
    means=X.mean(axis=0);scales=np.linalg.norm(X-means,axis=0);Z=(X-means)/scales
    centered=y-y.mean();seen={};beam=[()];exports=[];rejected=[];budget_rejected=0
    def score(subset):
        if subset not in seen:
            weights=np.linalg.lstsq(Z[:,subset],centered,rcond=None)[0]
            coeff=weights/scales[list(subset)];intercept=float(y.mean()-means[list(subset)]@coeff)
            mse=float(np.mean((X[:,subset]@coeff+intercept-y)**2));seen[subset]=(mse,coeff,intercept)
        return seen[subset]
    for size in range(1,min(cfg['max_terms'],len(features))+1):
        options={tuple(sorted(old+(i,))) for old in beam for i in range(len(features)) if i not in old};feasible=[]
        for subset in options:
            if parameter_cost([features[i] for i in subset])>10:budget_rejected+=1;continue
            feasible.append(subset)
        if not feasible:break
        ranked=sorted(feasible,key=lambda s:(score(s)[0],parameter_cost([features[i] for i in s]),len(s)))
        beam=ranked[:cfg['beam_width']]
        for subset in beam[:2]:
            mse,coeff,intercept=score(subset)
            try:
                item=export_sum([features[i] for i in subset],coeff,intercept,names)
                item['screen_mse']=mse;exports.append(item)
            except ValueError as e:rejected.append(dict(route='sparse',reason=str(e)))
    exports=sorted(exports,key=lambda c:(c['screen_mse'],c['expanded_nodes']))[:cfg['max_exports']]
    pysr_executed=False;pysr_rows=[]
    if use_pysr:
        from pysr import PySRRegressor
        model=PySRRegressor(niterations=cfg['pysr_iterations'],populations=cfg['pysr_populations'],
            population_size=cfg['pysr_population_size'],tournament_selection_n=5,
            binary_operators=['+','-','*','/'],unary_operators=[],maxsize=cfg['pysr_maxsize'],
            parsimony=.003,random_state=int(seed),deterministic=True,parallelism='serial',
            precision=cfg['pysr_precision'],timeout_in_seconds=cfg['pysr_timeout_seconds'],
            verbosity=0,progress=False,output_directory=str(Path(folder)/'pysr'),
            complexity_of_variables=[max(1,f['expanded_nodes']//2) for f in features])
        model.fit(X,y,variable_names=['F'+str(i) for i in range(len(features))]);pysr_executed=True
        for index,row in model.equations_.sort_values('loss').head(6).iterrows():
            expression=str(model.sympy(index=index))
            try:
                item=export_pysr(expression,features,names);item['screen_mse']=float(row['loss']);exports.append(item)
                pysr_rows.append(dict(expression=expression,loss=float(row['loss']),complexity=int(row['complexity'])))
            except (ValueError,SyntaxError) as e:rejected.append(dict(route='pysr',expression=expression,reason=str(e)))
    unique={c['code']:c for c in exports}
    return dict(candidates=list(unique.values()),audit=audit,selection_audit=selection_audit,
        active_features=[f['id'] for f in features],conditional_subset_fits=len(seen),
        parameter_budget_rejections_before_beam=budget_rejected,pysr_executed=pysr_executed,
        pysr_rows=pysr_rows,rejected_exports=rejected,seconds=time.monotonic()-started,policy=cfg,
        visible_residual_mse=residual_mse,input_scope='Visible fitting points only; no hidden labels')
