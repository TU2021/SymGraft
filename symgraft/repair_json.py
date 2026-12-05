import json,math
TAG="__s1_nonfinite_float_v1__"
def encode(v):
 if isinstance(v,float) and not math.isfinite(v):return {TAG:'nan' if math.isnan(v) else ('+inf' if v>0 else '-inf')}
 if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [encode(x) for x in v]
 return v
def hook(d):
 if len(d)==1 and TAG in d:return {'nan':float('nan'),'+inf':float('inf'),'-inf':float('-inf')}[d[TAG]]
 return d
def dumps(v,**kw):
 kw['allow_nan']=False
 return json.dumps(encode(v),**kw)
def loads(s,**kw):return json.loads(s,object_hook=hook,**kw)
