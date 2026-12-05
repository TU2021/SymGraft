"""Seven TP=1 engines on GPUs 0..7."""
import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import signal
import subprocess
import time
import urllib.request

PORTS=[int(p) for p in os.environ["H_PRIVATE_PORTS"].split(",")]

def stop_fleet(processes):
    for p in processes:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
    for p in processes:
        try:p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait()


def start_fleet(run,root,save):
    used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    assert len(used)==8 and all(int(used[i])<1024 for i in range(8)), 'Required GPUs 0..7 are occupied'
    processes=[]
    try:
        def ready(pair):
            p,port=pair
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError(f'Engine {port} exited with {p.returncode}')
                try:
                    urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2)
                    return
                except Exception:time.sleep(5)
            raise TimeoutError(f'Engine {port} startup timeout')
        for replica,port in enumerate(PORTS):
            cards=str(replica)
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=cards,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
            env['PATH']=str(root/'envs/train/bin')+':/usr/local/cuda/bin:'+env['PATH']
            cmd=[str(root/'envs/train/bin/python'),'-m','vllm.entrypoints.openai.api_server','--model',str(run/'model-step60'),
                 '--tensor-parallel-size','1','--gpu-memory-utilization','0.88','--max-model-len','32768','--max-num-seqs','8',
                 '--max-num-batched-tokens','1024','--enforce-eager','--dtype','bfloat16','--generation-config','vllm','--host','127.0.0.1','--port',str(port),
                 '--tool-call-parser','qwen3_coder','--enable-auto-tool-choice']
            save(run/f'engine-{replica}-command.json',{'command':cmd,'cuda_visible_devices':cards})
            with (run/f'engine-{replica}.log').open('a') as log:
                processes.append(subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            save(run/'engines-starting.json',[{'pid':p.pid,'port':PORTS[i],'gpus':[i]} for i,p in enumerate(processes)])
            if replica==0:
                ready((processes[0],port))
        save(run/'engines.json',[{'pid':p.pid,'port':port,'gpus':[i]} for i,(p,port) in enumerate(zip(processes,PORTS))])
        with ThreadPoolExecutor(max_workers=8) as ex:
            for f in as_completed([ex.submit(ready,pair) for pair in zip(processes,PORTS)]):f.result()
        return processes
    except BaseException:
        stop_fleet(processes)
        raise


class ClientPool:
    def __init__(self):
        from openai import AsyncOpenAI
        import httpx
        self.clients=[AsyncOpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=1800.0,max_retries=0,http_client=httpx.AsyncClient(limits=httpx.Limits(max_keepalive_connections=0),headers={'Connection':'close'})) for p in PORTS]
        from wire_audit import wrap_clients
        self.clients=wrap_clients(self.clients)
        from shared_resources import SharedSlots
        self.shared={id(c):SharedSlots('model-%d'%p,32)for c,p in zip(self.clients,PORTS)}
        self.available=asyncio.Queue()
        for _ in range(32):
            for client in self.clients:self.available.put_nowait(client)
    @asynccontextmanager
    async def lease(self):
        client=await self.available.get()
        try:
            async with self.shared[id(client)]:yield client
        finally:self.available.put_nowait(client)
    async def close(self):
        await asyncio.gather(*(c.close() for c in self.clients))
