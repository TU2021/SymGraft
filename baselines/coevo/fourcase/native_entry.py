"""Native entry plus durable fail-closed transport and observed process costs."""
from pathlib import Path
import sys,runpy,json,time,resource,os
from native_transport_guard import install
N=Path(__file__).resolve().parents[1];m=json.loads((N/'manifest.json').read_text());out=Path(sys.argv[sys.argv.index('--out')+1]);out.mkdir(parents=True,exist_ok=True);start=time.time();install(out,m['relay_port'])
from bench_adapter import BenchEvaluator
from numpy_module_guard import install as install_numpy_guard
install_numpy_guard(BenchEvaluator)
from approved_policy import install_embedding
install_embedding(out/'length-adaptation-events.jsonl')
(out/'effective-config.json').write_text(json.dumps(m,indent=2))
try:runpy.run_path(str(N/'source'/m['native_entry']),run_name='__main__')
finally:
 u=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN)
 (out/'native-wrapper-cost.json').write_text(json.dumps(dict(started_epoch=start,finished_epoch=time.time(),wall_seconds=time.time()-start,self_CPU_seconds=u.ru_utime+u.ru_stime,finished_children_CPU_seconds=c.ru_utime+c.ru_stime,unflushed_live_children_CPU_unknown=True,shared_serving_GPU_not_method_billing=True),indent=2))
