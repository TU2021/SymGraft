"""Visible-only feature screening, sparse subset search and shallow PySR search."""
import ast
import json
import os
from pathlib import Path
import time
import numpy as np
from features import feature_values,export_sum,export_pysr

POLICY=dict(max_active_features=24,max_terms=6,beam_width=4,max_exports=8,
            pysr_iterations=40,pysr_populations=8,pysr_population_size=30,
            pysr_maxsize=15,pysr_timeout_seconds=20,pysr_precision=64)


def matrix(bank,points):
    valid=[];cols=[];audit=[]
    for f in bank:
        try:
            col=feature_values(f,points);mean=float(np.mean(col)); centered=col-mean
            norm=float(np.linalg.norm(centered))
            if norm <= 1e-12*max(1.,float(np.linalg.norm(col))):raise ValueError('Constant feature')
            normalized=centered/norm
            # Exact numerical redundancy is screened, never interpreted as causal independence.
            if any(np.allclose(normalized,c,rtol=1e-10,atol=1e-12) or np.allclose(normalized,-c,rtol=1e-10,atol=1e-12) for c in cols):
                raise ValueError('Numerically duplicate on visible points')
            valid.append(f);cols.append(normalized);audit.append(dict(feature_id=f['id'],status='retained',mean=mean,norm=norm))
        except (ValueError,ArithmeticError,TypeError,IndexError) as e:
            audit.append(dict(feature_id=f['id'],status='excluded_for_this_search',reason=str(e)))
    return valid,np.column_stack(cols) if cols else np.empty((len(points),0)),audit


def compose(bank,fit_path,names,folder,seed,use_pysr=True,policy=None):
    cfg=dict(POLICY,**(policy or {}));started=time.monotonic()
    points=np.load(fit_path)['points'];y=points[:,0]
    features,Z,audit=matrix(bank,points)
    if not features:return dict(candidates=[],audit=audit,seconds=time.monotonic()-started,pysr_executed=False)
    centered=y-y.mean();ynorm=max(float(np.linalg.norm(centered)),1e-30)
    correlations=np.abs(Z.T@centered)/ynorm
    order=list(np.argsort(-correlations))
    raw=[i for i,f in enumerate(features) if any(s['kind']=='raw' for s in f['sources'])]
    selected=list(dict.fromkeys(raw+order))[:cfg['max_active_features']]
    features=[features[i] for i in selected]
    # Keep the original finite feature values to preserve direct symbolic export.
    X=np.column_stack([feature_values(f,points) for f in features])
    means=X.mean(axis=0);scales=np.linalg.norm(X-means,axis=0)
    Z=(X-means)/scales
    seen={};beam=[()];exports=[];rejected=[]
    def score(subset):
        if subset not in seen:
            weights=np.linalg.lstsq(Z[:,subset],centered,rcond=None)[0]
            coeff=weights/scales[list(subset)]
            intercept=float(y.mean()-means[list(subset)]@coeff)
            pred=X[:,subset]@coeff+intercept
            mse=float(np.mean((pred-y)**2))
            seen[subset]=(mse,coeff,intercept)
        return seen[subset]
    for size in range(1,min(cfg['max_terms'],len(features))+1):
        options={tuple(sorted(old+(i,))) for old in beam for i in range(len(features)) if i not in old}
        ranked=sorted(options,key=lambda s:(score(s)[0],len(s)))
        beam=ranked[:cfg['beam_width']]
        for subset in beam[:2]:
            mse,coeff,intercept=score(subset)
            try:
                item=export_sum([features[i] for i in subset],coeff,intercept,names)
                item['screen_mse']=mse;exports.append(item)
            except ValueError as e:rejected.append(dict(route='sparse',reason=str(e)))
    # Keep useful alternatives at different sizes rather than only the largest fit.
    exports=sorted(exports,key=lambda c:(c['screen_mse'],c['expanded_nodes']))[:cfg['max_exports']]
    pysr_executed=False;pysr_rows=[]
    if use_pysr:
        from pysr import PySRRegressor
        # Sequential Julia searches run only in isolated worker processes.
        model=PySRRegressor(niterations=cfg['pysr_iterations'],populations=cfg['pysr_populations'],
            population_size=cfg['pysr_population_size'],tournament_selection_n=5,binary_operators=['+','-','*','/'],unary_operators=[],
            maxsize=cfg['pysr_maxsize'],parsimony=.003,random_state=int(seed),deterministic=True,
            parallelism='serial',precision=cfg['pysr_precision'],timeout_in_seconds=cfg['pysr_timeout_seconds'],
            verbosity=0,progress=False,output_directory=str(Path(folder)/'pysr'),
            complexity_of_variables=[max(1,f['expanded_nodes']//2) for f in features])
        model.fit(X,y,variable_names=['F'+str(i) for i in range(len(features))])
        pysr_executed=True
        frame=model.equations_
        for index,row in frame.sort_values('loss').head(6).iterrows():
            expression=str(model.sympy(index=index))
            try:
                item=export_pysr(expression,features,names)
                item['screen_mse']=float(row['loss']);exports.append(item)
                pysr_rows.append(dict(expression=expression,loss=float(row['loss']),complexity=int(row['complexity'])))
            except (ValueError,SyntaxError) as e:rejected.append(dict(route='pysr',expression=expression,reason=str(e)))
    # Exact complexity is measured after expansion; no complexity discount is used for final competition.
    unique={c['code']:c for c in exports}
    return dict(candidates=list(unique.values()),audit=audit,active_features=[f['id'] for f in features],
        conditional_subset_fits=len(seen),pysr_executed=pysr_executed,pysr_rows=pysr_rows,
        rejected_exports=rejected,seconds=time.monotonic()-started,policy=cfg,
        input_scope='Visible fitting points only; no hidden labels or reward paths')
