"""Owned host queue: numerical gate, matched development, pilot, then full Synth."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[1]))
import argparse,fcntl,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(('@SYMGRAFT_RUNTIME_ROOT@'.replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
CAMPAIGN=ROOT/'runs/GR-increments-20261008'
sys.path.insert(0,str(CAMPAIGN/'implementation/base-source'))
from notebook_fleet import start_fleet,stop_fleet

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--host',choices=['g0003','g0007'],required=True);args=parser.parse_args()
    home=CAMPAIGN/args.host;home.mkdir(parents=True,exist_ok=True)
    engines=[];child=None
    with (home/'host.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def status(phase,**kw):save(home/'status.json',dict(phase=phase,pid=os.getpid(),host=args.host,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
        def cleanup(signum,frame):
            if child and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
            raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,cleanup);signal.signal(signal.SIGINT,cleanup)
        try:
            variant='prune' if args.host=='g0003' else 'shape'
            sample=CAMPAIGN/('development-'+variant)
            env=os.environ.copy();env.update(PYTHONPATH=str(sample/'source')+':'+str(sample/'source-snapshot'),
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
            report=home/'mechanism-tests.json'
            if not report.exists():
                status('NUMERICAL_PREFLIGHT')
                subprocess.run([str(ROOT/'envs/g-feature/bin/python'),str(sample/'source/test_incremental.py'),'--output',str(report)],env=env,check=True)
            assert json.loads(report.read_text())['passed']>=15
            status('STARTING_FLEET');engines=start_fleet(home,ROOT,save)
            for phase in (['development-control','development-prune','full-prune'] if args.host=='g0003' else ['development-shape','full-shape']):
                run=CAMPAIGN/phase;manifest=json.loads((run/'manifest.json').read_text())
                complete=run/('development-complete.json' if manifest['stage']=='development' else 'full-complete.json')
                if complete.exists():continue
                if manifest['stage']=='full':
                    # Require a completed matched development baseline and this variant before release.
                    while not (CAMPAIGN/'development-control/development-complete.json').exists():
                        failed=CAMPAIGN/'g0003/status.json'
                        if failed.exists() and json.loads(failed.read_text())['phase']=='FAILED':raise RuntimeError('Development control host failed; full gate closed')
                        status('WAITING_DEVELOPMENT_CONTROL');time.sleep(10)
                    ctrl=json.loads((CAMPAIGN/'development-control/comparisons/synth-round-05.json').read_text())['GR-control']
                    own=json.loads((CAMPAIGN/('development-'+variant)/'comparisons/synth-round-05.json').read_text())['GR-'+variant]
                    assert ctrl['completed']==own['completed']==32
                    save(run/'development-approved.json',dict(control_mean_reward=ctrl['mean_reward'],variant_mean_reward=own['mean_reward'],
                        control_acc=ctrl['acc_counts'],variant_acc=own['acc_counts'],criteria='Implementation and actual mechanism gates; performance reported, not benchmark tuning'))
                env=os.environ.copy();env.update(GR_RUN=str(run),GR_GROUP=manifest['group'],GR_VARIANT=manifest['variant'],
                    GR_STAGE=manifest['stage'],GR_FIRST_BASE=manifest['first_base'],GR_REUSE_FLEET='1',
                    PYTHONPATH=str(run/'source')+':'+str(run/'source-snapshot'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                    TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
                status('RUNNING_STAGE',stage=phase,run=str(run))
                with (run/'pipeline.log').open('a') as log:
                    child=subprocess.Popen([str(ROOT/'envs/train/bin/python'),str(run/'source/run_incremental.py')],
                        env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                save(run/'launch.json',dict(pid=child.pid,host=args.host,stage=phase,parent_queue_pid=os.getpid(),
                    launched_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                rc=child.wait()
                if rc!=0 or not complete.exists():raise RuntimeError(f'{phase} failed exit={rc}; artifacts preserved')
                status('STAGE_COMPLETE',stage=phase)
            status('COMPLETE')
        except Exception as exc:
            status('FAILED',error=repr(exc));save(home/'gate-failed.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
        finally:
            if child and child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            if engines:stop_fleet(engines)
if __name__=='__main__':main()

