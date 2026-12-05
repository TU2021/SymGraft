"""Read-only strict checkpoint/source boundary before the first fresh recovered episode."""
import hashlib,json,os,sqlite3,time
from pathlib import Path
_DONE=False

def guard():
 global _DONE
 path=os.environ.get('GR_CHECKPOINT_RESUME_PROOF')
 if _DONE or not path:return
 proof=Path(path);data=json.loads(proof.read_text());run=Path(os.environ['GR_RUN'])
 for path,digest in data['completed_summary_hashes'].items():
  assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
 for path,digest in data['execution_source_hashes'].items():
  assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
 con=sqlite3.connect('file:'+str(run/'request-ledger.sqlite3')+'?mode=ro',uri=True)
 counts=con.execute('select phase,count(*) from calls group by phase').fetchall();con.close()
 assert [list(r) for r in counts]==data['prior_calls'],counts
 assert json.loads((run/'synth/GR-ablation-H/synth-0108/round-19/native-trajectory-budget-check.json').read_text())['phase']=='PASS'
 out=proof.parent/'before-first-fresh-PASS.json'
 assert not out.exists(),'No automatic second recovery attempt'
 out.write_text(json.dumps(dict(epoch=time.time(),phase='PASS',completed_summary_hashes=len(data['completed_summary_hashes']),source_hashes=len(data['execution_source_hashes']),prior_calls=counts,no_new_model_calls_before_boundary=True),indent=2))
 _DONE=True
