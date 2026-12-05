import json
import os
import subprocess
import tempfile
import time
import uuid

def execute(payload, timeout=35):
    name='s1sr-'+uuid.uuid4().hex
    image=os.environ.get('S1_SR_SANDBOX_IMAGE','s1-sr-tools:0.2')
    args=['docker','run','--rm','-i','--name',name,'--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=64','--cpus=1','--memory=2g','--memory-swap=2g','--user=65534:65534','--tmpfs=/tmp:rw,noexec,nosuid,size=128m','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1',image,'python','-m','s1sr.worker']
    try:
        with tempfile.TemporaryFile() as input_file, tempfile.TemporaryFile() as output_file, tempfile.TemporaryFile() as error_file:
            input_file.write(json.dumps(payload).encode()); input_file.seek(0)
            proc=subprocess.Popen(args,stdin=input_file,stdout=output_file,stderr=error_file)
            deadline=time.monotonic()+timeout
            while proc.poll() is None:
                too_large=os.fstat(output_file.fileno()).st_size+os.fstat(error_file.fileno()).st_size > 1024*1024
                if time.monotonic()>deadline or too_large:
                    subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)
                    proc.kill(); proc.wait()
                    return {'valid':False,'error':'output_limit' if too_large else 'execution_timeout'}
                time.sleep(0.05)
            output_file.seek(0); error_file.seek(0)
            raw=output_file.read(1024*1024).decode(errors='replace')
            if proc.returncode: return {'valid':False,'error':error_file.read(4096).decode(errors='replace')[-1200:]}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                # Some numerical libraries write directly to fd1, bypassing Python
                # redirect_stdout. The worker emits its protocol on one final line.
                lines = raw.splitlines()
                for i in range(len(lines)-1, -1, -1):
                    try: result = json.loads(lines[i])
                    except json.JSONDecodeError: continue
                    if isinstance(result, dict) and isinstance(result.get('valid'), bool):
                        noise = '\n'.join(lines[:i] + lines[i+1:])
                        if noise.strip():
                            if payload.get('mode') == 'analyze':
                                result['output'] = result.get('output', '') + '\n' + noise
                            else: result['native_diagnostics'] = noise
                        return result
                raise
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)
        return {'valid':False,'error':'execution_timeout'}
    except (ValueError,OSError) as e: return {'valid':False,'error':str(e)[:1000]}
