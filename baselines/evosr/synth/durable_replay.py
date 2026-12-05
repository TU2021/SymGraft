"""Replay durable native responses and fitting results without repeating sampling."""
import json, time, hashlib, difflib
from pathlib import Path
import numpy as np

class ReplayMismatch(BaseException):
    pass
class ReplayReady(BaseException):
    pass
class Replay:
    def __init__(self, state, out, only=False):
        self.out=Path(out);self.only=only
        self.responses=[json.loads(l) for l in (Path(state)/'responses.jsonl').read_text().splitlines()]
        self.fits=[json.loads(l) for l in (Path(state)/'fit-events.jsonl').read_text().splitlines()]
        by_fe={r['fe']:r for r in self.fits}
        self.fits=[by_fe.get(i,dict(fe=i,mse=None,params=None,missing_result=True)) for i in range(1,max(by_fe)+1)]
        self.complexities=json.loads((Path(state)/'native-complexities.json').read_text())
        self.i=0;self.j=0;self.started=time.time();self.live=False
    def record(self,phase,**extra):
        d=dict(phase=phase,replayed_responses=self.i,total_saved_responses=len(self.responses),
               replayed_fits=self.j,total_saved_fits=len(self.fits),seconds=time.time()-self.started,**extra)
        (self.out/'replay-status.json').write_text(json.dumps(d,indent=2))
    def transition(self):
        if self.j!=len(self.fits) or self.i!=len(self.responses):
            self.record('MISMATCH',error='Saved responses and fits exhausted at different native points')
            raise ReplayMismatch('Replay counters did not align')
        if not self.live:
            self.live=True;self.record('VERIFIED_LIVE_BOUNDARY')
            if self.only:raise ReplayReady()
    def response(self,prompt):
        if self.i>=len(self.responses):
            self.transition();return None
        row=self.responses[self.i];saved=row['request']['messages'][0]['content']
        if prompt!=saved:
            diff='\n'.join(difflib.unified_diff(saved.splitlines(),prompt.splitlines(),fromfile='saved',tofile='replayed'))
            (self.out/'replay-prompt-diff.txt').write_text(diff)
            self.record('MISMATCH',call_id=row['call_id'],error='Native prompt differs')
            raise ReplayMismatch(f'Native prompt replay mismatch at call {self.i+1}')
        self.i+=1
        if self.i%25==0:self.record('REPLAYING')
        return row['response']['choices'][0]['message']['content']
    def complexity(self,code,original):
        if not self.live:
            key=hashlib.sha256(code.encode()).hexdigest()
            rows=self.complexities.get(key)
            if rows:
                same=[r for r in rows if r['sample_index']==self.j]
                return (same or rows)[-1]['complexity']
        return original(code)
    def fit(self,fe):
        if fe>len(self.fits):
            self.transition();return None
        row=self.fits[fe-1];self.j=fe
        if row.get('missing_result'):
            raise RuntimeError('Replay of native fitting exception before result was logged')
        with (self.out/'replayed-fit-events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        return row['mse'],None if row.get('params') is None else np.asarray(row['params'])
